# The assistant's step

One step = the assistant's model reads what is new in a conversation and writes until its answer ends or it asks for tools. The loop around it
(tools, limits, undo, what is kept of old messages) is the app's. A step runs in the core pack's worker through `StepRunner`
([core-api.md §8a](core-api.md)): `StepRequest { entry, params, so_far, vram_bytes }`. Nothing here names a model's own format: every model gets
the same conversation and gives the same answer form, so a conversation can go on with another model.

Code: `python/plugins/graft-core-nodes/src/graft_core/assistant/`.

## Entries

| Entry | Does |
|---|---|
| `graft_core.assistant.step:step` | reads and writes |
| `graft_core.assistant.step:prepare` | the same `params`; loads the model, puts it on the card and reads the messages given, writes nothing. For the first letter typed in the box: with the system message and the tools alone it reads what every later step starts with |

## Params

```jsonc
{
  "model": "/models/llm/x/Model-Q4_0.gguf",   // the model file, absolute
  "name": "Qwen3.5 9B",                        // what sentences and "Loaded now" call it; default: the file's name
  "picture_file": "/models/llm/x/mmproj.gguf", // or null / absent: the model cannot see, pictures become "[picture: name.png]"
  "messages": [ … ],                           // below; in "step" the last one is of role user or tool, and one is of role user
  "tools": [ {"name": "run", "description": "…", "parameters": { /* JSON Schema of an object */ }} ],  // default []
  "context": 32768,                            // tokens the conversation and the answer may take together
  "new_tokens": 4096,                          // how long the answer may get, with thinking, calls and what `so_far` holds
  "thinking": 0,                               // 0: answers at once; n: may think first, for n tokens at most
  "sampling": {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "seed": 0}   // each optional; temperature 0: always the likeliest word
}
```

An unknown param or message field is refused (`invalid_input`).

**Messages**, oldest first:

```jsonc
{"role": "system", "text": "…"}                                   // at most one, the first
{"role": "user", "text": "…", "pictures": ["/abs/one.png"]}       // pictures: optional, shown before the text, made smaller than one megapixel
{"role": "assistant", "text": "…", "thinking": "…", "calls": [{"name": "run", "arguments": {}}]}   // thinking, calls: optional
{"role": "tool", "text": "…", "pictures": []}                     // one per call, in the order of the calls
```

- The assistant message of a finished step is its `message` from the result, word for word. The model then goes on from the very tokens it wrote and
  only the new messages are read. A changed one is read again.
- Keep the start (system message, tools) the same from step to step and put what changes at the end of the newest message: what is the same up to
  some point is not read twice. A new user message, or an edit of an old one, costs reading from there on.
- Control marks of a model that occur in a text are taken apart; text from files and tools cannot end a message or begin a call.

**Schemas.** `type` (one or a list: `object array string number integer boolean null`), `properties`, `required`, `additionalProperties` (a
schema; absent or false: only the named ones), `items`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`, `oneOf` (as `anyOf`), `minimum` and `maximum` of integers,
`$ref` to `#/$defs/…`. `{}` is any JSON. An object without `properties` and without `additionalProperties: false` takes any fields. `description`, `title`, `default`, `examples` and `format` are
only read by the model. Other words are refused, so a schema never promises what a call does not hold.

## Events while it runs

| Event | When |
|---|---|
| `Progress {activity: "load", step, total}` | the model is read from its file, in layers |
| `Progress {activity: "place"}` | it goes to the card (0 of 1, 1 of 1) |
| `Progress {activity: "look", step, total}` | pictures are looked at |
| `Progress {activity: "read", step, total}` | tokens read of those that are new; only when they take more than one part (1,024) |
| `Text {port: "thinking"}` | the thoughts; without the marks and blank lines around them |
| `Text {port: "answer"}` | the answer, Markdown; the same |
| `Text {port: "tool"}` | the name of a tool and a line end (`"edit_graph\n"`), as soon as it is known, before its arguments are written |

A port's text is only ever added to. The arguments of a call come in the result.

## Result

```jsonc
{
  "message": {"role": "assistant", "text": "…", "thinking": "…", "calls": [{"name": "run", "arguments": {}}]},  // append it as it is
  "stop": "end",          // end | calls | length | context
  "cut_call": null,       // the tool whose call the length limit cut off, when its name was known; that call is not in "calls"
  "context": 32768,       // what could be used: less than asked when the card has no room (16384)
  "tokens": {"prompt": 5210, "kept": 5010, "read": 200, "written": 64, "thinking": 0},
  "seconds": {"load": 0.0, "read": 0.1, "first": 0.2, "write": 1.1},   // first: from the start of the step to the first token
  "streamed": false,      // true: the model did not fit the card and was streamed, so it was slow
  "searches": 0           // how often no likely word fitted a call and the whole vocabulary was searched
}
```

`thinking` and `calls` are always there (`""`, `[]`). `calls` parse and fit their schemas.

- `end`: the answer is complete. `calls` (at most 8 in a step): run them, append one tool message for each, start the next step.
- `length`: `new_tokens` or the context was used up. To go on: the text as `so_far`, and a larger `new_tokens`.
- `context`: nothing was written, the conversation does not fit `context` (fewer than 256 tokens would be left for the answer). Leave out older
  messages and start the step again; `tokens.prompt` says how long it is.
- `prepare` gives `context`, `tokens`, `seconds` and `streamed`.

## Stop, pause, go on (`so_far`)

`so_far` = the text of the step by port, as it was sent. The engine fills it in after a pause for a run; for Continue the app sets it, with the same `params`.

- The step goes on after exactly that text, sends only what is new, and its result holds the whole message. With the same `seed` the text is the same as without the stop.
- This also works in a new worker or after Unload. Then everything is read again and a call that was begun is written again from its start, for the same
  tool; its name is not sent twice. What follows may be worded differently then: read in other parts, the numbers are rounded differently, and two words that
  were equally likely change places.
- A stop takes effect between two tokens, two layers of a reading, two layers of a load and two pieces of the move to the card: in under 0.3 s with the largest model.
- Not to go on but to answer again ("Try again"): no `so_far`, another `seed`.

## What is kept

The worker keeps one conversation: its tokens, what the model remembers of them, and up to four saved places to go back to. Another chat or another
model replaces it. At a saved place it keeps what cannot be cut back: the running states of linear-attention layers (Qwen3.5, Qwen4; Qwen4's
n-gram layer also its last two tokens and the last nine places of its convolution) and the window of Gemma's layers; Qwen4's indexers keep one key
for every whole block of four tokens with the rest, and the block that is not whole yet at the saved place. Between steps it is in RAM, listed in `model_state` as "Assistant conversation" (`graft_core.assistant`), and Free VRAM, Unload and Unload All release
it; the next step reads the conversation again.

## Memory

Before it starts a step works out what it needs beside the model: the conversation, the reading, the pictures. Idle models make room. When that is not enough: the context is
16,384 instead of 32,768; then the model is streamed (`streamed`); then the step fails. A step that runs out of memory all the same releases everything, and starts
once more by itself with 16,384, smaller parts and the model streamed; text already sent is not sent again.

Held on the card at most, with a conversation of 32,000 tokens (measured, for `vram_bytes`): Qwen3.8 27B 21.8 GB, Qwen3.5 9B 8.4 GB, Qwen3.5 4B 5.7 GB, Gemma 4 12B
10.1 GB; with 15,000 tokens 20.1, 7.6, 4.7 and 9.8 GB. Gemma's layers with a window remember only their last 1,024 tokens, so its conversation grows by 16 kB a token.

Qwen4 35B-A3B is a mixture of 256 experts a layer, 8 of them at work for a token. Its experts go to the card when they all fit beside the step's
needs; else each layer has a cache of the experts used most, as large as the room allows (at least the 8 a token takes), counted as the model's
memory, and the others come from pinned RAM (when a quarter of the RAM and no less than 8 GB stay free beside them) or from the file, copied
while the experts already there compute. A cache that fits is kept as it is from step to step unless a tenth of the experts more would fit. Its
n-gram table (11.5 GB in the file) never goes to the card: the rows a token needs are read from the file and made numbers on the processor. So it
fills the card: 22.6 GB held with 15,000 tokens and 23.4 GB with 32,000 on a 24 GB card.

## Errors

| Kind | Message | What helps |
|---|---|---|
| `out_of_memory` | "Not enough memory for Qwen3.5 9B" (what other programs hold is added when it is much) | a smaller model |
| `model_load` | the file is gone, damaged, or no language model that can write | choose a model |
| `unsupported` | a model this version cannot run | choose a model |
| `invalid_input` | params, a message, a schema or a picture that cannot be read | a fault of the caller, except the picture: its path is in the message |
| `dependency`, `worker_crashed`, `internal` | as for nodes | Try again |

After any of them the next step works: it reads what it needs again.
