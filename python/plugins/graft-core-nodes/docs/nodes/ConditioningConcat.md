# Concat conditioning

Append the tokens of `from` (its first entry) to every entry of `to` along the token axis, with what the family keeps per token (the sound's text of LTX, masks); pooled output and everything else stay those of `to`.

## Inputs

- **to** (`Conditioning<A>`)
- **from** (`Conditioning<A>`)

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/ConditioningConcat`, category `conditioning/combine`.
