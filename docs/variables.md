# Variables and secrets

Variables are named values your workflows read, like environment variables but kept by Graft: an address in one
place, an API key in the system keychain. A workflow holds only the name, so you can share it without your keys,
and someone else's workflow gets nothing by naming a key it does not know the site of.

## Setting them

Preferences > Variables lists them like a `.env` file: NAME, value, Secret on or off, and for a secret its
"Only send to" sites. Paste or import a `.env` file to fill it. From the command line:

```sh
graft vars set ISEKAI_URL https://isekai.example.com
graft vars set ISEKAI_KEY --secret --send-to isekai.example.com    # the value is read from standard input
graft vars list
graft vars delete ISEKAI_KEY
```

A name is letters, digits and `_`, not starting with a digit (`ISEKAI_KEY`, `R2_SECRET_KEY`).

## Plain and secret

- **Plain**: the value is kept in `variables.toml` in Graft's data folder and comes out of the Variable node as text.
- **Secret**: the value is kept only in the system keychain (Secret Service on Linux, Credential Manager on Windows,
  Keychain on macOS). It is never shown again once saved, only replaced. The Variable node gives a Secret, which fits
  only the Key input of [HTTP request](../crates/graft-std/docs/nodes/HttpRequest.md) and the key inputs of
  [Upload to object storage](../crates/graft-std/docs/nodes/UploadObjectStorage.md): never a text, preview, save or
  prompt input. Its value is read at the moment a request is sent.

## Only send to

Every secret names the sites it is for: a host (`isekai.example.com`), a host and port (`localhost:3000`) or an
address (its host is used). Graft refuses to send the secret anywhere else, before anything leaves the machine, and
does not follow redirects for these requests. A secret without a site is never sent.

## What keeps only the name

The workflow file, pictures saved with their workflow, run manifests, the cache, the effects ledger, logs, errors and
everything an agent sees over MCP hold the variable's name, never a secret's value. If a server repeats the key in
its answer or its error, Graft shows `[NAME]` in its place.

Graft never reads the system's own environment variables for this: a workflow from a stranger could otherwise ask for
`AWS_SECRET_ACCESS_KEY`.

## When a variable is missing

A Variable node whose name nothing is stored under stops the run with "ISEKAI_KEY is not set. Add it in
Preferences > Variables." A secret marked Secret but without a saved value reads the same.

## Known limits

- Only plain keys: no OAuth, logins, cookies or sessions.
- Runs that Isekai Core starts itself (its Generation page) speak ComfyUI's API; Graft cannot receive them.
- A headless Graft without a keychain cannot read secrets.
