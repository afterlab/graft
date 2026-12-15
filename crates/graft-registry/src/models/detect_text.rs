//! Text encoder rules: CLIP-L, T5-XXL and umT5-XXL (safetensors and GGUF).

use super::{Detected, Header, detect::find};

const TEXT_PREFIXES: &[&str] = &[
    "",
    "text_encoders.clip_l.transformer.",
    "text_encoders.t5xxl.transformer.",
];

pub(super) fn detect_text_encoder(h: &Header) -> Option<Detected> {
    clip(h).or_else(|| t5(h)).or_else(|| t5_gguf(h))
}

/// CLIP text transformer (`text_model.encoder.layers.*`): hidden size 768 is CLIP-L.
fn clip(h: &Header) -> Option<Detected> {
    let (_, emb) = find(
        h,
        TEXT_PREFIXES,
        "text_model.embeddings.token_embedding.weight",
    )?;
    h.has_prefix("text_model.encoder.layers.").then_some(())?;
    let hidden = emb.shape.get(1).copied().unwrap_or(0);
    let mut d = Detected::new(
        "text_encoder",
        format!("CLIP text model: text_model.encoder.layers, hidden size {hidden}"),
    );
    if hidden == 768 {
        d.subtype = Some("clip_l".into());
        Some(d)
    } else {
        d.subtype = Some(if hidden == 1280 { "clip_g" } else { "clip" }.into());
        Some(d.unsupported(format!(
            "CLIP text model with hidden size {hidden} (the prototype uses CLIP-L)"
        )))
    }
}

/// T5 encoder in transformers naming; `d_model` 4096 is the XXL encoder FLUX uses.
fn t5(h: &Header) -> Option<Detected> {
    let q = h.tensor("encoder.block.0.layer.0.SelfAttention.q.weight")?;
    Some(t5_result(
        q.shape.first().copied().unwrap_or(0),
        is_umt5(h, "shared.weight"),
        "T5 encoder: encoder.block.0.layer.0.SelfAttention.q.weight",
    ))
}

/// T5 encoder in GGUF (llama.cpp naming): architecture `t5` or `t5encoder`.
fn t5_gguf(h: &Header) -> Option<Detected> {
    let arch = h.gguf.as_ref()?.architecture.as_deref()?;
    if !matches!(arch, "t5" | "t5encoder") {
        return None;
    }
    let width = h
        .tensor("enc.blk.0.attn_q.weight")
        .and_then(|t| t.shape.first().copied())
        .unwrap_or(0);
    Some(t5_result(
        width,
        is_umt5(h, "token_embd.weight"),
        &format!("T5 encoder: GGUF architecture {arch}"),
    ))
}

/// umT5-XXL (Wan) has T5-XXL's layers and another vocabulary: 256384 tokens against 32128.
fn is_umt5(h: &Header, embedding: &str) -> bool {
    h.tensor(embedding)
        .is_some_and(|t| t.shape.contains(&256_384))
}

fn t5_result(d_model: u64, umt5: bool, rule: &str) -> Detected {
    let mut d = Detected::new("text_encoder", format!("{rule}, d_model {d_model}"));
    if d_model == 4096 && umt5 {
        d.subtype = Some("umt5_xxl".into());
        d.rule = format!("{}, umT5's vocabulary", d.rule);
        d
    } else if d_model == 4096 {
        d.subtype = Some("t5xxl".into());
        d
    } else {
        d.subtype = Some("t5".into());
        d.unsupported(format!(
            "T5 encoder with d_model {d_model} (the prototype uses T5-XXL)"
        ))
    }
}
