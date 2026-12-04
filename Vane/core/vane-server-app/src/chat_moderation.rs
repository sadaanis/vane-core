//! In-process `O(n)` chat moderation & per-user spam tracking powered by `rustrict 0.7.39`.
//!
//! Neutralizes Unicode homoglyphs, inserted spacing, zero-width obfuscation, and leetspeak at
//! ~3 MB/s directly inside the dedicated server process while tracking per-user flood/repetition
//! rate limits with zero external network round-trips.

use std::collections::HashMap;
use std::time::Duration;

use rustrict::{
    BlockReason, Censor, Context, ContextProcessingOptions, ContextRateLimitOptions,
    ContextRepetitionLimitOptions, Type,
};

/// Maximum accepted raw UTF-8 chat message length in bytes.
pub const MAX_CHAT_MESSAGE_BYTES: usize = 512;

/// Normalized reason a chat message was blocked outright instead of delivered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatBlockReason {
    /// Message was empty or whitespace-only.
    Empty,
    /// Message exceeded [`MAX_CHAT_MESSAGE_BYTES`].
    TooLong,
    /// Severe hate speech / unsafe content blocked outright.
    SevereInappropriate,
    /// User exceeded server chat rate limit.
    RateLimited,
    /// User spammed repeated/near-identical messages.
    RepetitiveSpam,
    /// User is muted.
    Muted,
}

/// Outcome of moderating one player chat message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatModerationOutcome {
    /// Clean message passed unmodified.
    Allowed(String),
    /// Profanity / obfuscated slurs were censored cleanly (`*` replacement) while preserving flow.
    Censored {
        /// Filtered safe message text.
        filtered: String,
        /// `true` if `rustrict` classified the text as severe toxicity.
        severe: bool,
    },
    /// Message blocked outright (severe violation, spam flood, or muted).
    Blocked(ChatBlockReason),
}

/// Configuration for [`ChatModerator`].
#[derive(Debug, Clone)]
pub struct ChatModerationConfig {
    /// Maximum allowed characters/bytes per message (default `512`).
    pub max_message_bytes: usize,
    /// Block severe toxicity (`SEVERE`) instead of only starring it out.
    pub block_severe: bool,
    /// Minimum burst limit per user window.
    pub rate_limit_messages: usize,
    /// Rate limit rolling window duration.
    pub rate_limit_window: Duration,
}

impl Default for ChatModerationConfig {
    fn default() -> Self {
        Self {
            max_message_bytes: MAX_CHAT_MESSAGE_BYTES,
            block_severe: true,
            rate_limit_messages: 5,
            rate_limit_window: Duration::from_secs(4),
        }
    }
}

/// Dedicated-server in-process chat filter & per-user spam/repetition moderator.
pub struct ChatModerator {
    config: ChatModerationConfig,
    options: ContextProcessingOptions,
    user_contexts: HashMap<String, Context>,
}

impl Default for ChatModerator {
    fn default() -> Self {
        Self::new(ChatModerationConfig::default())
    }
}

impl ChatModerator {
    /// Creates a new [`ChatModerator`] with the specified policy.
    pub fn new(config: ChatModerationConfig) -> Self {
        let options = ContextProcessingOptions {
            block_if_empty: true,
            block_if_muted: true,
            block_if_severely_inappropriate: config.block_severe,
            rate_limit: Some(ContextRateLimitOptions {
                limit: config.rate_limit_window,
                burst: u8::try_from(config.rate_limit_messages)
                    .unwrap_or(u8::MAX)
                    .max(1),
                ..ContextRateLimitOptions::default()
            }),
            repetition_limit: Some(ContextRepetitionLimitOptions {
                limit: 2,
                memory: Duration::from_secs(30),
                ..ContextRepetitionLimitOptions::default()
            }),
            ..ContextProcessingOptions::default()
        };

        Self {
            config,
            options,
            user_contexts: HashMap::new(),
        }
    }

    /// Moderates `raw_message` from `user_id` (e.g. player Biscuit `sub` or `EndpointId`).
    pub fn moderate(&mut self, user_id: &str, raw_message: &str) -> ChatModerationOutcome {
        let trimmed = raw_message.trim();
        if trimmed.is_empty() {
            return ChatModerationOutcome::Blocked(ChatBlockReason::Empty);
        }
        if trimmed.len() > self.config.max_message_bytes {
            return ChatModerationOutcome::Blocked(ChatBlockReason::TooLong);
        }

        // Fast O(n) rustrict analysis normalizing Unicode homoglyphs, spacing, and leetspeak.
        let (censored_preview, analysis) = Censor::from_str(trimmed).censor_and_analyze();

        let ctx = self.user_contexts.entry(user_id.to_owned()).or_default();
        match ctx.process_with_options(trimmed.to_owned(), &self.options) {
            Ok(processed) => {
                if analysis.is(Type::INAPPROPRIATE) || processed != trimmed {
                    let final_text = if processed == trimmed {
                        censored_preview
                    } else {
                        processed
                    };
                    ChatModerationOutcome::Censored {
                        filtered: final_text,
                        severe: analysis.is(Type::SEVERE),
                    }
                } else {
                    ChatModerationOutcome::Allowed(processed)
                }
            }
            Err(reason) => ChatModerationOutcome::Blocked(map_block_reason(&reason)),
        }
    }

    /// Mutes a player for `duration` inside their per-user moderation context.
    pub fn mute_user(&mut self, user_id: &str, duration: Duration) {
        let ctx = self.user_contexts.entry(user_id.to_owned()).or_default();
        ctx.mute_for(duration);
    }

    /// Clears tracking state for a disconnected player to bound server memory.
    pub fn remove_user(&mut self, user_id: &str) {
        self.user_contexts.remove(user_id);
    }
}

fn map_block_reason(reason: &BlockReason) -> ChatBlockReason {
    match reason {
        BlockReason::Empty => ChatBlockReason::Empty,
        BlockReason::Spam(_) => ChatBlockReason::RateLimited,
        BlockReason::Repetitious(_) => ChatBlockReason::RepetitiveSpam,
        BlockReason::Muted(_) => ChatBlockReason::Muted,
        BlockReason::Inappropriate(_) | _ => ChatBlockReason::SevereInappropriate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allows_clean_messages_and_censors_obfuscated_leetspeak_and_homoglyphs() {
        let mut moderator = ChatModerator::default();

        // Clean gaming callout passes untouched.
        assert_eq!(
            moderator.moderate("pilot_1", "GG! Flanking the orbital station at 2 km."),
            ChatModerationOutcome::Allowed("GG! Flanking the orbital station at 2 km.".to_owned())
        );

        // Spaced + leetspeak profanity is detected and censored or blocked cleanly.
        let obfuscated = moderator.moderate("pilot_2", "what the f u c k is going on");
        assert!(
            matches!(
                obfuscated,
                ChatModerationOutcome::Censored { .. } | ChatModerationOutcome::Blocked(_)
            ),
            "expected spaced profanity to be censored or blocked, got {obfuscated:?}"
        );

        // Unicode Cyrillic homoglyph ('а' U+0430 / 'ѕ' U+0455) evasion is caught cleanly.
        let homoglyph = moderator.moderate("pilot_3", "you are an \u{0430}\u{0455}\u{0455}hole");
        assert!(
            matches!(
                homoglyph,
                ChatModerationOutcome::Censored { .. } | ChatModerationOutcome::Blocked(_)
            ),
            "expected homoglyph evasion to be caught, got {homoglyph:?}"
        );
    }

    #[test]
    fn tracks_per_user_repetition_spam_and_mute_state() {
        let mut moderator = ChatModerator::default();
        let _ = moderator.moderate("spammer", "buy gold at sketchy site");
        let _ = moderator.moderate("spammer", "buy gold at sketchy site");
        let third = moderator.moderate("spammer", "buy gold at sketchy site");
        assert!(
            matches!(
                third,
                ChatModerationOutcome::Blocked(
                    ChatBlockReason::RepetitiveSpam | ChatBlockReason::RateLimited
                )
            ),
            "expected repeated spam to be blocked, got {third:?}"
        );

        // Separate user is unaffected by spammer's rate/repetition state.
        assert!(matches!(
            moderator.moderate("clean_user", "hello squad"),
            ChatModerationOutcome::Allowed(_)
        ));

        // Explicit mute blocks user cleanly.
        moderator.mute_user("clean_user", Duration::from_secs(60));
        assert_eq!(
            moderator.moderate("clean_user", "can anyone hear me?"),
            ChatModerationOutcome::Blocked(ChatBlockReason::Muted)
        );
    }
}
