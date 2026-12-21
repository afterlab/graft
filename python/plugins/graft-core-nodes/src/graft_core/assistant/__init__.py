"""The built-in assistant's model in the worker: one step of a conversation (docs/contracts/assistant-step.md).

- `step`: the entries, what a step needs on the card and what it does when there is not enough;
- `session`: the conversation the worker keeps, its memory in RAM between steps and the places it can go back to;
- `template`: a conversation as the tokens of one model;
- `writing`: choosing the next token, and what the written tokens mean: thoughts, answer, calls;
- `calls`: the state machine that lets only calls through which parse and fit their schema."""
