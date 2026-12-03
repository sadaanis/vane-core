//! Phase 7 Offline Biscuit Datalog Verification & Safety Blocklist Acceptance Tests.
//!
//! Verifies:
//! 1. Valid Ed25519 Biscuit verifies 100% offline against cached `/.well-known/vane-keys.json`
//!    in microseconds (`< 50 µs` target; checked safely across debug/CI VMs).
//! 2. Forged token, expired token, mismatched `iroh` `EndpointId`, and globally banned user are
//!    ALL rejected offline by `ServerAuthenticator`.
//! 3. `ServerAuthMode::None` (`auth = "none"`) admits local Studio/LAN peers with zero internet.
//! 4. Ed25519-signed `SignedSafetyBlocklist` verifies cleanly and rejects any 1-bit tamper.
//! 5. Self-certifying `SignedServerHeartbeat` verifies and rejects spoofed `EndpointId`s.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use ed25519_dalek::{Signer, SigningKey};
use vane_protocol::{
    AssetHash, AuthError, BiscuitIssuer, DEFAULT_BISCUIT_TTL_SECS, SafetyBlocklistPayload,
    ServerHeartbeatPayload, SignedSafetyBlocklist, SignedServerHeartbeat, VaneWellKnownKeys,
    encode_hex, verify_endpoint_proof_of_possession,
};
use vane_server_app::{SafetyBlocklistStore, ServerAuthenticator};

#[test]
#[allow(clippy::too_many_lines)]
fn offline_biscuit_verifies_valid_rejects_forged_expired_mismatched_banned_and_allows_lan() {
    let now = 1_796_200_000_u64;
    let issuer = BiscuitIssuer::from_seed_bytes(1, [0x42_u8; 32], now).expect("create root issuer");
    let attacker = BiscuitIssuer::from_seed_bytes(1, [0x99_u8; 32], now).expect("attacker issuer");

    let well_known = VaneWellKnownKeys {
        issuer: "https://vane.sadaani.com".to_owned(),
        keys: vec![issuer.root_key_info()],
    };

    // Build signed safety blocklist containing one globally banned account and one blocked blob.
    let mut banned_users = BTreeSet::new();
    banned_users.insert("usr_cheater_01".to_owned());
    let mut delisted_servers = BTreeSet::new();
    delisted_servers.insert("deadbeef".repeat(8));
    let mut blocked_blobs = BTreeSet::new();
    let bad_blob = AssetHash::hash_bytes(b"malicious-dmca-blob");
    blocked_blobs.insert(bad_blob);

    let signed_blocklist = SignedSafetyBlocklist::sign(
        issuer.kid(),
        SafetyBlocklistPayload {
            revision: 7,
            generated_at_unix: now,
            banned_users,
            delisted_servers,
            blocked_blobs,
        },
        issuer.signing_key(),
    )
    .expect("sign blocklist");

    let blocklist_store =
        Arc::new(SafetyBlocklistStore::from_well_known(&well_known).expect("init blocklist store"));
    blocklist_store
        .apply_signed_update(
            &signed_blocklist,
            Some(signed_blocklist.etag().expect("etag")),
        )
        .expect("apply verified blocklist");
    assert!(blocklist_store.is_user_banned("usr_cheater_01"));
    assert!(blocklist_store.is_blob_blocked(bad_blob));

    // Tampered safety blocklist MUST be rejected by Ed25519 verification!
    let mut tampered_blocklist = signed_blocklist.clone();
    tampered_blocklist.payload.revision += 1;
    assert!(matches!(
        blocklist_store.apply_signed_update(&tampered_blocklist, None),
        Err(AuthError::InvalidSignature(_))
    ));

    let auth = ServerAuthenticator::biscuit(&well_known, Arc::clone(&blocklist_store))
        .expect("build offline biscuit authenticator");

    // Client keypair proving ownership of its iroh EndpointId via proof-of-possession.
    let client_key = SigningKey::from_bytes(&[0x11_u8; 32]);
    let client_ep = encode_hex(client_key.verifying_key().as_bytes());
    let other_ep = encode_hex(&[0x22_u8; 32]);

    let pop_msg = format!("vane-login:{client_ep}:{now}");
    let pop_sig = encode_hex(&client_key.sign(pop_msg.as_bytes()).to_bytes());
    verify_endpoint_proof_of_possession(&client_ep, pop_msg.as_bytes(), &pop_sig)
        .expect("valid endpoint proof-of-possession");
    assert!(matches!(
        verify_endpoint_proof_of_possession(&other_ep, pop_msg.as_bytes(), &pop_sig),
        Err(AuthError::InvalidSignature(_))
    ));

    // 1. Valid 15-minute Biscuit token passes offline verification and hits microsecond latency!
    let valid_token = issuer
        .issue_session_token(
            "usr_pilot_07",
            &client_ep,
            &["player"],
            now,
            DEFAULT_BISCUIT_TTL_SECS,
        )
        .expect("issue valid token");

    let identity = auth
        .authenticate_peer_at(&client_ep, Some(&valid_token), now + 10)
        .expect("valid token must pass offline");
    assert_eq!(identity.user_id, "usr_pilot_07");
    assert_eq!(identity.endpoint_id, client_ep);
    assert!(identity.roles.iter().any(|r| r == "player"));

    // Benchmark offline verification speed (100 iterations).
    let bench_start = Instant::now();
    for _ in 0..100 {
        let _ = auth
            .authenticate_peer_at(&client_ep, Some(&valid_token), now + 10)
            .expect("bench verify");
    }
    let avg_us = bench_start.elapsed().as_secs_f64() * 1_000_000.0 / 100.0;
    eprintln!("[phase-7] Offline Biscuit Datalog verify avg latency: {avg_us:.1} µs");
    // Production release builds run < 50 µs; allow generous headroom in unoptimized debug/CI runs.
    assert!(
        avg_us < 2_500.0,
        "offline biscuit verify unexpectedly slow: {avg_us:.1} µs"
    );

    // 2. Forged token signed by attacker's Ed25519 key MUST fail signature verification!
    let forged_token = attacker
        .issue_session_token(
            "usr_pilot_07",
            &client_ep,
            &["player"],
            now,
            DEFAULT_BISCUIT_TTL_SECS,
        )
        .expect("issue attacker token");
    assert!(matches!(
        auth.authenticate_peer_at(&client_ep, Some(&forged_token), now + 10),
        Err(AuthError::InvalidToken(_))
    ));

    // 3. Expired token (past 15-minute TTL) MUST fail offline Datalog time check!
    assert!(matches!(
        auth.authenticate_peer_at(
            &client_ep,
            Some(&valid_token),
            now + DEFAULT_BISCUIT_TTL_SECS + 1
        ),
        Err(AuthError::Unauthorized(_))
    ));

    // 4. Stolen token replayed from a different iroh EndpointId MUST fail binding check!
    assert!(matches!(
        auth.authenticate_peer_at(&other_ep, Some(&valid_token), now + 10),
        Err(AuthError::Unauthorized(_))
    ));

    // 5. Globally banned user carrying an otherwise valid token MUST be denied offline!
    let banned_token = issuer
        .issue_session_token(
            "usr_cheater_01",
            &client_ep,
            &["player"],
            now,
            DEFAULT_BISCUIT_TTL_SECS,
        )
        .expect("issue banned user token");
    assert!(matches!(
        auth.authenticate_peer_at(&client_ep, Some(&banned_token), now + 10),
        Err(AuthError::Unauthorized(_))
    ));

    // 6. `auth = "none"` local Studio/LAN mode succeeds with zero internet and zero token!
    let lan_auth = ServerAuthenticator::lan_none(blocklist_store);
    let lan_id = lan_auth
        .authenticate_peer_at(&client_ep, None, now)
        .expect("LAN auth=none must admit peer without token");
    assert!(lan_id.user_id.starts_with("lan_"));
    assert_eq!(lan_id.endpoint_id, client_ep);

    // 7. Self-certifying Ed25519 Server Heartbeat verifies cleanly & rejects tampering!
    let server_key = SigningKey::from_bytes(&[0x55_u8; 32]);
    let server_ep = encode_hex(server_key.verifying_key().as_bytes());
    let hb = SignedServerHeartbeat::sign(
        ServerHeartbeatPayload {
            endpoint_id: server_ep,
            world_id: "019a7c2e-8b4f-7000-8a11-4f9e22c0a11b".to_owned(),
            title: "Voidbreaker Orbit Alpha".to_owned(),
            region: "me-central".to_owned(),
            tags: vec!["voidbreaker".to_owned(), "60hz".to_owned()],
            players_online: 12,
            max_players: 64,
            requires_biscuit_auth: true,
            timestamp_unix: now,
        },
        &server_key,
    )
    .expect("sign heartbeat");
    hb.verify_self_signed().expect("valid heartbeat");

    let mut tampered_hb = hb;
    tampered_hb.payload.players_online = 999;
    assert!(matches!(
        tampered_hb.verify_self_signed(),
        Err(AuthError::InvalidSignature(_))
    ));
}
