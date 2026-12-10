//! Engine assembly + lifecycle state, modeled on `meow_app::run()`.
//!
//! meow-rs exposes no stop/lifecycle API (its `run()` spawns bare
//! `tokio::spawn` tasks and blocks on a signal), so this module hand-rolls the
//! wiring. Every engine generation runs on its **own** tokio runtime, owned by
//! [`EngineState`]: the kernel detaches work with bare `tokio::spawn` all over
//! the place (each accepted connection in the mixed listener, url-test /
//! fallback health-check loops, the UDP NAT sweeper, provider refreshers, DNS
//! client tasks), none of which is reachable from the handful of top-level
//! `JoinHandle`s we could keep. Shutting the runtime down is the only way to
//! cancel *and* await all of it, so stop leaves nothing behind. The caller-
//! supplied SOCKS/DNS/controller endpoints are forced onto the parsed config
//! before any listener starts, ignoring whatever ports the YAML declared —
//! except Clash-compatible `allow-lan` / `bind-address` / `mixed-port`, which
//! control whether a LAN-facing mixed listener is also exposed.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;

use dashmap::DashMap;
use meow_api::log_stream::LogMessage;
use meow_api::routes::DnsServerHandle;
use meow_api::ApiServer;
use meow_config::proxy_provider::ProxyProvider;
use meow_config::proxy_provider_refresh::ProxyProviderRefreshSupervisor;
use meow_config::rule_provider::RuleProvider;
use meow_config::rule_provider_refresh::RefreshSupervisor as RuleProviderRefreshSupervisor;
use meow_config::{ListenerSpec, NamedListener};
use meow_dns::DnsServer;
use meow_listener::{MixedListener, SnifferRuntime};
use meow_tunnel::{TrackedTcp, Tunnel};
use parking_lot::RwLock;
use tokio::runtime::Runtime;
use tokio::sync::broadcast;
use tracing::{error, info, warn};

/// How long [`EngineState::shutdown`] waits for the generation's worker
/// threads to wind down. Every task future is dropped as part of the shutdown
/// regardless; the bound only caps the wait for a task stuck in a synchronous
/// poll (or a `spawn_blocking` job), so stop can never hang the caller.
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);

/// Marks the data plane unhealthy whenever a critical listener task exits,
/// including unwinding through a panic. Runtime shutdown may also drop the
/// guard, which is harmless because the EngineState is being removed anyway.
struct CriticalTaskHealthGuard(Arc<AtomicBool>);

impl Drop for CriticalTaskHealthGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Live engine instance: one generation of tunnel + listeners + background
/// tasks, all running on `runtime`. Tear it down with [`EngineState::shutdown`]
/// — that cancels and awaits everything the generation spawned (accepted
/// connections and health-check loops included) before releasing the tunnel.
pub struct EngineState {
    pub tunnel: Tunnel,
    /// Runtime private to this generation. Every task the kernel spawned
    /// while assembling and serving this engine lives here and dies with it.
    pub runtime: Runtime,
    pub socks_port: i32,
    pub dns_port: i32,
    pub controller_addr: String,
    /// Mixed/SOCKS listeners are not owned by meow's API mutation layer, so
    /// their unexpected exit is a hard data-plane health failure.
    listener_health: Arc<AtomicBool>,
    /// Shared with the controller. A DNS hot-rebind replaces the handle in
    /// this slot, so health checks always inspect the CURRENT DNS task.
    dns_server: Arc<RwLock<Option<DnsServerHandle>>>,
    /// Keep provider members reachable for network-change session flushing,
    /// including members not currently selected by a route/group.
    proxy_providers: Arc<DashMap<String, Arc<ProxyProvider>>>,
}

impl EngineState {
    pub fn is_healthy(&self) -> bool {
        if !self.listener_health.load(Ordering::Acquire) {
            return false;
        }
        self.dns_server
            .read()
            .as_ref()
            .is_some_and(|server| !server.task.is_finished())
    }

    /// Reset every socket/session that may have been tied to the previous
    /// physical network path without rebuilding the whole engine. This is the
    /// v0.31 kernel's native recovery primitive: cached mux/AnyTLS/Hysteria2
    /// sessions, DNS pools, tracked TCP and UDP NAT state are all flushed.
    pub fn flush_network_state(&self) {
        let mut extra_roots = Vec::new();
        for provider in self.proxy_providers.iter() {
            extra_roots.extend(provider.value().slot.read().iter().cloned());
        }
        let flush = self.tunnel.flush_for_outbound_interface_change(
            TrackedTcp::Cancel,
            extra_roots,
        );
        info!(
            "network-state flush: tcp={} udp={} dns={} adapters={}",
            flush.tcp, flush.udp, flush.dns, flush.adapters
        );
    }

    /// Stop this generation: cancel every task on its runtime and wait
    /// (bounded) for the worker threads to drop them. Returns the tunnel —
    /// now quiescent, no relay or probe holds a clone any more — so the
    /// caller can take its final traffic snapshot before dropping it.
    pub fn shutdown(self) -> Tunnel {
        let EngineState {
            tunnel, runtime, ..
        } = self;
        if tokio::runtime::Handle::try_current().is_ok() {
            runtime.shutdown_background();
        } else {
            runtime.shutdown_timeout(SHUTDOWN_TIMEOUT);
        }
        tunnel
    }
}

/// Build the runtime for one engine generation — 2 workers to stay lean
/// under the Network Extension's ~15 MB memory ceiling.
pub fn build_runtime() -> anyhow::Result<Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("meow-engine")
        .enable_all()
        .build()
        .map_err(|e| anyhow::anyhow!("build engine runtime: {e}"))
}

/// Load `<config_path>`, force the runtime endpoints, and start the tunnel,
/// DNS server, REST API, and mixed (SOCKS5+HTTP) listener on the *current*
/// runtime — the caller drives this future on the generation's own runtime
/// (see [`build_runtime`]) so every task spawned below belongs to it.
/// Returns the assembled [`EngineState`] (the runtime is attached by the
/// caller, which owns it while this future runs).
///
/// SOCKS / DNS / controller ports always bind loopback at the caller-supplied
/// addresses (transparent-proxy and REST clients need stable, private
/// endpoints). LAN exposure is Clash-compatible and driven entirely by the
/// YAML:
///
/// - `allow-lan: true` → additionally expose a mixed listener on
///   `bind-address`:`mixed-port` (defaults: `0.0.0.0` and `socks_port`).
/// - When that LAN port equals `socks_port`, the two merge into a single
///   `0.0.0.0` listener (local-proxy mode: one port serves loopback + LAN).
/// - DNS and the external controller stay loopback regardless of `allow-lan`.
///
/// DNS and mixed listeners are bound eagerly before startup returns, so an
/// occupied or invalid critical data-plane endpoint is a hard start failure
/// rather than a warning from a detached task after the tunnel reports ready.
pub async fn assemble(
    config_path: String,
    home: String,
    socks_port: i32,
    dns_port: i32,
    controller_addr: String,
    secret: String,
) -> anyhow::Result<AssembledEngine> {
    clear_saved_global_selection(&home).await?;
    let mut config = load_config_pinned(&config_path, &home).await?;

    // Force inbound / DNS / controller endpoints regardless of the YAML.
    let socks_addr: SocketAddr = format!("127.0.0.1:{socks_port}").parse()?;
    let dns_addr: SocketAddr = format!("127.0.0.1:{dns_port}").parse()?;
    let parsed_api_addr: SocketAddr = controller_addr
        .parse()
        .map_err(|e| anyhow::anyhow!("controller_addr '{controller_addr}': {e}"))?;
    let api_addr = if parsed_api_addr.ip().is_loopback() {
        parsed_api_addr
    } else {
        warn!("controller_addr '{parsed_api_addr}' is not loopback; overriding IP to 127.0.0.1");
        SocketAddr::new(
            IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            parsed_api_addr.port(),
        )
    };

    // Clash-compatible allow-lan. BaoLianDeng always owns one private
    // loopback mixed endpoint; allow-lan optionally adds/merges a LAN bind.
    let allow_lan = config.general.allow_lan;
    let lan_bind = lan_bind_address(allow_lan, &config.general.bind_address);
    let yaml_mixed = config.listeners.mixed_port.filter(|&p| p > 0);
    let lan_proxy_port: u16 = if allow_lan {
        yaml_mixed.unwrap_or(socks_addr.port())
    } else {
        0
    };
    let lan_merged = allow_lan && lan_proxy_port == socks_addr.port();

    config.listeners.named = vec![NamedListener {
        name: "mixed".to_string(),
        spec: ListenerSpec::Mixed,
        port: socks_addr.port(),
        listen: if lan_merged {
            lan_bind.clone()
        } else {
            "127.0.0.1".to_string()
        },
        max_connections: 0,
        route_override: None,
        routing_mark: None,
    }];
    if allow_lan && !lan_merged {
        config.listeners.named.push(NamedListener {
            name: "mixed-lan".to_string(),
            spec: ListenerSpec::Mixed,
            port: lan_proxy_port,
            listen: lan_bind.clone(),
            max_connections: 0,
            route_override: None,
            routing_mark: None,
        });
    }
    config.listeners.mixed_port = Some(socks_addr.port());
    config.listeners.socks_port = None;
    config.listeners.http_port = None;
    config.listeners.tproxy_port = None;
    config.dns.listen_addr = Some(dns_addr);

    // The embedder exposes only its private loopback HTTP controller.
    config.api.external_controller = Some(api_addr);
    config.api.external_controller_tls = None;
    config.api.external_controller_unix = None;
    config.api.external_controller_pipe = None;
    config.api.secret = if secret.is_empty() {
        None
    } else {
        Some(secret)
    };

    // Shared runtime state mirroring the v0.31 meow-app startup wiring.
    let raw_config = Arc::new(RwLock::new(config.raw.clone()));
    let health_specs =
        meow_config::extract_health_check_specs(config.raw.proxy_groups.as_deref().unwrap_or(&[]));

    let proxy_providers: Arc<DashMap<String, Arc<ProxyProvider>>> = {
        let map = DashMap::new();
        for (name, provider) in config.proxy_providers {
            map.insert(name, provider);
        }
        Arc::new(map)
    };
    let rule_providers: Arc<RwLock<HashMap<String, Arc<RuleProvider>>>> =
        Arc::new(RwLock::new(config.rule_providers));

    // Create the supervisors now because the API owns shared handles to them,
    // but do not start their network work until routing is published and all
    // critical local endpoints have bound successfully.
    let rule_provider_refresh = Arc::new(RuleProviderRefreshSupervisor::default());
    let proxy_provider_refresh = Arc::new(ProxyProviderRefreshSupervisor::default());

    let named_for_api = config.listeners.named.clone();
    let secret_for_api = config.api.secret.clone();
    let cors_for_api = config.api.cors.clone();
    let external_ui = config.api.external_ui.clone();
    let resolver = Arc::clone(&config.dns.resolver);
    let tcp_keepalive = config.listeners.tcp_keepalive.clone();
    let lan_acl = Arc::clone(&config.listeners.lan_acl);

    // Proxy-server hostname resolution must use the config's DNS view rather
    // than libc getaddrinfo. BaoLianDeng's sanitizer enables DNS in practice.
    if config.dns.enabled {
        meow_common::set_host_resolver(Arc::new(
            meow_dns::ResolverHostHook::new_with_proxy_resolver(
                Arc::clone(&config.dns.resolver),
                config.dns.proxy_resolver.clone(),
            ),
        ));
    } else {
        meow_common::clear_host_resolver();
    }

    // v0.31 routing/state wiring. Sharing the resolver slot is important:
    // DNS hot reloads and type:dns/provider nodes must all observe one live
    // resolver generation.
    let tunnel = Tunnel::new_with_slot(Arc::clone(&config.dns.resolver_slot));
    tunnel.set_selection_backing(Arc::clone(&config.selection));
    tunnel.set_dialer_registry(config.provider_dialer_registry.clone());
    tunnel.set_dns_outbound_cell(Arc::clone(&config.provider_dns_cell));
    tunnel.set_mode(config.general.mode);
    tunnel.set_connection_notes(config.general.connection_notes);
    tunnel.set_tcp_idle_timeout(config.general.tcp_idle_timeout);
    tunnel.set_process_lookup_mode(config.general.find_process_mode);
    tunnel.update_routing(
        config.proxies,
        config.rules,
        config.sub_rules,
        config.dialer_registry,
    );
    tunnel.spawn_background_tasks();

    if let Some(cell) = &config.dns.respect_rules_cell {
        meow_tunnel::rules_dialer::publish(
            cell,
            &tunnel,
            config.dns.respect_rules_bootstrap.clone(),
        );
    }
    tunnel.reconcile_health_checks(&health_specs);

    let sniffer = Arc::new(SnifferRuntime::new(config.sniffer));
    let auth = config.auth;

    // Bind ALL critical endpoints before any serve task is spawned. Startup
    // therefore cannot report success with a missing DNS/SOCKS/API listener.
    let dns_server = DnsServer::new(resolver, dns_addr);
    let bound_dns = dns_server
        .bind()
        .await
        .map_err(|e| anyhow::anyhow!("DNS server bind {dns_addr}: {e}"))?;
    let dns_slot = dns_server.resolver_slot();
    let dns_socket = bound_dns.socket_weak();

    let mut bound_listeners = Vec::with_capacity(config.listeners.named.len());
    for nl in &config.listeners.named {
        let ip: IpAddr = nl
            .listen
            .parse()
            .map_err(|e| anyhow::anyhow!("listener '{}' bind '{}': {e}", nl.name, nl.listen))?;
        let addr = SocketAddr::new(ip, nl.port);
        let socket = tokio::net::TcpListener::bind(addr)
            .await
            .map_err(|e| anyhow::anyhow!("listener '{}' bind {addr}: {e}", nl.name))?;
        let listener = MixedListener::new(tunnel.clone(), addr, nl.name.clone())
            .with_sniffer(Arc::clone(&sniffer))
            .with_auth(Arc::clone(&auth))
            .with_max_connections(nl.max_connections)
            .with_tcp_keepalive(tcp_keepalive.clone())
            .with_lan_acl(Arc::clone(&lan_acl))
            .with_route_override(nl.route_override.clone())
            .with_routing_mark(nl.routing_mark);
        bound_listeners.push((nl.name.clone(), listener, socket));
    }

    let api_socket = tokio::net::TcpListener::bind(api_addr)
        .await
        .map_err(|e| anyhow::anyhow!("API server bind {api_addr}: {e}"))?;

    // At this point the candidate is genuinely startable: routing is live and
    // every critical local endpoint is bound. Only now publish provider
    // failures and start refresh/deferred-fetch work. This mirrors meow-app's
    // "commit, then supervise" lifecycle and avoids a first fetch racing an
    // empty dialer registry.
    rule_provider_refresh.reconcile(&rule_providers);
    config.dropped_providers.record();
    proxy_provider_refresh.reconcile(&proxy_providers, config.raw.proxy_providers.as_ref());
    meow_config::proxy_provider::spawn_deferred_initial_fetches(&proxy_providers);

    let listener_health = Arc::new(AtomicBool::new(true));

    // DNS task lives in the same mutable handle the API uses for hot reload.
    // EngineState health therefore follows replacement listeners as well.
    let dns_server_handle = Arc::new(RwLock::new(None));
    let dns_task = tokio::spawn(async move {
        if let Err(e) = bound_dns.run().await {
            error!("DNS server error: {e}");
        } else {
            error!("DNS server exited unexpectedly");
        }
    });
    *dns_server_handle.write() = Some(DnsServerHandle {
        listen: dns_addr,
        task: dns_task,
        resolver_slot: dns_slot,
        socket: Some(dns_socket),
    });

    for (name, listener, socket) in bound_listeners {
        let health = Arc::clone(&listener_health);
        tokio::spawn(async move {
            let _health_guard = CriticalTaskHealthGuard(health);
            let result = listener.run_on(socket).await;
            match result {
                Ok(()) => error!("Listener '{name}' exited unexpectedly"),
                Err(e) => error!("Listener '{name}' error: {e}"),
            }
        });
    }

    // Controller state. NTP reconciliation is intentionally omitted in the
    // embedded build; all networking/routing/provider/DNS mutation surfaces
    // needed by BaoLianDeng are wired to their live v0.31 supervisors.
    {
        let (log_tx, _log_rx) = broadcast::channel::<LogMessage>(16);
        let api_server = ApiServer::new(
            tunnel.clone(),
            Some(api_addr),
            secret_for_api,
            cors_for_api,
            Some(config_path.clone()),
            Arc::clone(&raw_config),
            log_tx,
            Arc::clone(&proxy_providers),
            Arc::clone(&rule_providers),
            Arc::clone(&rule_provider_refresh),
            Arc::clone(&proxy_provider_refresh),
            named_for_api,
            external_ui.as_deref(),
            Arc::clone(&dns_server_handle),
            config.provider_dialer_registry.clone(),
            None,
        );
        tokio::spawn(async move {
            if let Err(e) = api_server.run_on(api_socket).await {
                error!("API server error: {e}");
            }
        });
    }

    info!(
        "meow engine v0.31.0 started: socks={socks_port} dns={dns_port} controller={api_addr}          allow_lan={allow_lan} lan_proxy={lan_proxy_port}"
    );

    Ok(AssembledEngine {
        tunnel,
        socks_port,
        dns_port,
        controller_addr: api_addr.to_string(),
        listener_health,
        dns_server: dns_server_handle,
        proxy_providers,
    })
}

/// Output of [`assemble`]: everything in [`EngineState`] except the runtime
/// the caller was already holding while it drove the future.
pub struct AssembledEngine {
    pub tunnel: Tunnel,
    pub socks_port: i32,
    pub dns_port: i32,
    pub controller_addr: String,
    listener_health: Arc<AtomicBool>,
    dns_server: Arc<RwLock<Option<DnsServerHandle>>>,
    proxy_providers: Arc<DashMap<String, Arc<ProxyProvider>>>,
}

impl AssembledEngine {
    /// Attach the runtime this engine was assembled on.
    pub fn with_runtime(self, runtime: Runtime) -> EngineState {
        EngineState {
            tunnel: self.tunnel,
            runtime,
            socks_port: self.socks_port,
            dns_port: self.dns_port,
            controller_addr: self.controller_addr,
            listener_health: self.listener_health,
            dns_server: self.dns_server,
            proxy_providers: self.proxy_providers,
        }
    }
}

/// Resolve the LAN bind address from Clash-style `allow-lan` / `bind-address`.
///
/// meow defaults `bind-address` to `127.0.0.1` even when `allow-lan` is true;
/// Clash treats missing/`*` as all interfaces. Map those to `0.0.0.0`.
fn lan_bind_address(allow_lan: bool, bind_address: &str) -> String {
    if !allow_lan {
        return "127.0.0.1".to_string();
    }
    match bind_address.trim() {
        "" | "*" | "127.0.0.1" | "::1" => "0.0.0.0".to_string(),
        other => other.to_string(),
    }
}

/// Load a config with geodata paths pinned to the bridge home dir.
///
/// meow's geodata discovery goes through a home-dir OnceLock the bridge leaves unset;
/// to guarantee GEOIP/GEOSITE rules find `<home>/Country.mmdb` and
/// `<home>/geosite.dat` (and never `$HOME/.config/meow`), we inject explicit
/// `geodata.*-path` overrides into the config before parsing. When the config
/// already pins those paths the original file is loaded directly. The pinned
/// copy is written into the home dir so `load_config`'s `cache_dir` (used for
/// rule/proxy-provider resolution) still resolves to the home dir.
async fn load_config_pinned(config_path: &str, home: &str) -> anyhow::Result<meow_config::Config> {
    let original = tokio::fs::read_to_string(config_path).await?;
    let pinned = crate::geodata::pin_geodata_paths(&original, home);
    let raw = meow_config::parse_raw_yaml(&pinned)?;

    // A Network Extension cannot wait for a remote subscription before its
    // own tunnel exists. v0.31 added this policy specifically for mobile/VPN
    // embedders: startup consumes any usable cache immediately, registers an
    // empty provider otherwise, and the supervisors below fetch/repopulate it
    // after routing is live.
    meow_config::set_provider_fetch_deadline(Some(Duration::ZERO));

    // meow-app installs these process-wide dial policies BEFORE build_config:
    // provider/geodata/ECH fetches may dial while the config is being built,
    // so installing them afterwards would miss the first network activity.
    meow_common::set_global_interface_name(raw.interface_name.as_deref());
    meow_common::dial::set_tcp_concurrent(meow_config::effective_tcp_concurrent(
        raw.tcp_concurrent,
    ));
    meow_common::set_outbound_tcp_keepalive(
        meow_config::resolve_outbound_tcp_keepalive(&raw)?,
    );

    // Preserve the on-disk config's cache/provider containment root even when
    // geodata path pinning changed the YAML in memory. This replaces the old
    // temporary-file reload and uses v0.31's public raw/build split directly.
    let cache_dir = meow_config::resource_cache_dir_for_config_path(config_path);
    let config = meow_config::build_config(raw, Some(cache_dir.as_path())).await?;

    // Health checks and API delay probes read this process-global policy.
    meow_proxy::health::set_unified_delay(config.raw.unified_delay.unwrap_or(false));
    Ok(config)
}

/// Older app builds PUT their guessed GLOBAL target into the engine cache.
/// Clear only that entry before loading; real per-group choices stay intact.
/// GLOBAL now follows the config's explicit definition or the engine default.
async fn clear_saved_global_selection(home: &str) -> anyhow::Result<()> {
    let path = std::path::Path::new(home).join("selector-cache.json");
    let bytes = match tokio::fs::read(&path).await {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    // meow-rs itself treats malformed stores as empty.
    let Ok(mut selections) = serde_json::from_slice::<HashMap<String, String>>(&bytes) else {
        return Ok(());
    };
    if selections.remove("GLOBAL").is_some() {
        let tmp = path.with_extension("json.tmp");
        tokio::fs::write(&tmp, serde_json::to_vec(&selections)?).await?;
        tokio::fs::rename(&tmp, &path).await?;
    }
    Ok(())
}
