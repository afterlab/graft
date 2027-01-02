# Variables and secrets

Variables are named values your workflows read, like environment variables but kept by Graft: an address in one
place, an API key in the system keychain. A workflow holds only the name, so you can share it without your keys,
and someone else's workflow gets nothing by naming a key it does not know the site of.

## Setting them

Preferences > Variables lists them: the name, the value of a plain one, and for a secret the sites it may be sent to. **Add Variable…**
and **Edit…** open a dialog with the name, the value, Secret and "Only send to"; it is stored when you press Save. **Remove…** asks first.

<p align="center">
  <img src="images/variables-page.jpg" alt="Preferences on the page Variables: API_URL and STYLE, two plain values, each with Edit and Remove, with Add Variable… above the list and the .env import below it">
</p>

- A saved secret's value is never shown again. Editing it shows "Saved. Type to replace it.": leave the value empty to
  keep it (and change only its sites), type a new one to replace it.
- A secret needs at least one "Only send to" site before it can be saved.
- Under Import, **Paste…** and **Import File…** read `NAME=value` lines. Plain names are saved as plain values. Names that
  look like a key, token or password (`API_KEY`, `S3_SECRET_KEY`) become secrets: a dialog lists what was found and
  asks which sites the secrets may be sent to before anything is saved, so a key never lands in a
  variable that can be sent anywhere. Nothing is shown or logged of the values.

From the command line:

```sh
graft vars set API_URL https://api.example.com
graft vars set API_KEY --secret --send-to api.example.com    # the value is read from standard input
graft vars list
graft vars remove API_KEY
```

A name is letters, digits and `_`, not starting with a digit (`API_KEY`, `R2_SECRET_KEY`).

## Plain and secret

- **Plain**: the value is kept in `variables.toml` in Graft's data folder and comes out of the Variable node as text.
- **Secret**: the value is kept only in the system keychain (Secret Service on Linux, Credential Manager on
  Windows). It is never shown again once saved, only replaced. The Variable node gives a Secret, which fits
  only the Key input of [HTTP request](../crates/graft-std/docs/nodes/HttpRequest.md) and the key inputs of
  [Upload to object storage](../crates/graft-std/docs/nodes/UploadObjectStorage.md): never a text, preview, save or
  prompt input. Its value is read at the moment a request is sent.

## In a workflow

The **Variable** node's Name field takes the NAME you type, or one picked from the list behind its caret, which says
which names are secrets. A chip beside the name says "secret" or "plain", or "not saved: add" for a name nothing is stored
under (a click opens Preferences > Variables with that name ready).

<p align="center">
  <img src="images/variable-picker.jpg" alt="A workflow that sends a picture to an API. A Variable node has the list of saved variables open under its Name field: API_KEY (secret) and API_URL">
</p>

The **fields** of an HTTP request are edited as rows, not as JSON: click the Fields row and the rows editor opens. Each row
is a name, a value and a kind: Text, Yes / no (sent as true or false) or List (`a, b, c` is sent as a JSON list). A row can
take its value from a wire instead of typing it: **Wired** makes it `{0}`, the node's first value input (the node adds that
input for you). Rows are sent in order, before the file. The workflow file keeps the plain list it always had:
`[{"name": "title", "value": "Sunset", "kind": "text"}]`.

<p align="center">
  <img src="images/fields-editor.jpg" alt="The rows editor of an HTTP request: the rows title, tags and isPublic with a Wired button, a kind and Remove on each, and Add field, Cancel and Save below">
</p>

The templates **Send a picture to an API** and **Upload to object storage** (Templates, group Publishing) are set up this
way with the made-up names `API_URL`, `API_KEY`, `S3_ENDPOINT`, `S3_ACCESS_KEY` and `S3_SECRET_KEY`: add those
variables with your own values and sites, and run.

## A workflow from someone else

A workflow opened from a file, a bundle or a picture's embedded workflow that this computer did not make or save came from
elsewhere, whoever opened it: you in the window or an agent. Two things follow.

**It asks before it sends.** One that holds an HTTP request or an Upload to object storage node asks once before its first
run which sites it will contact, and names the files and assets that go there or that it makes something of. A site is the
host of each address; for an address that comes from a Variable node, the host of that variable's value when it is a plain variable that is set (`files.example.net (from variable API_URL)`), else the variable's name. Run goes on and remembers the
answer for that workflow (its id and those sites) in the data folder, so no later run, batch or picture asks again; Cancel
sends nothing. It asks again only when the workflow later names a new site (or a variable's address now points to another host).
Saving a workflow from outside on this computer before its first run does not make it yours: it still asks until you
have said Run. A workflow you made or copied here never asks, nor does a bundle or a picture made from it, wherever you move or sync
them. One thing is asked about there too: a site that the file names and that was not in the workflow when you last saved or
ran it here. Then the question is about that site alone.

**It reads only in its own folder.** A file or folder it names anywhere else (by a full path, `..`, a link, or a text a node
makes) is shown as missing, and Graft neither looks at it nor copies or packs it. **Locate** (or Choose Folder) on the node,
or setting the input to another file yourself, lets this workflow read what you chose, and it is remembered. Nodes you
copy out of such a workflow take files outside its folder along as names only. A material (`material.json`) or a 3D file (glTF, GLB,
OBJ, MTL) in the folder that itself names a file outside is missing in the same way, until you locate it. Your own workflows read
files anywhere, and so do those an earlier Graft ran on this computer, unless it knew them as someone else's. A workflow that
this computer has never seen, such as one synced from your second computer, counts as from elsewhere the first time.

<p align="center">
  <img src="images/publish-question.jpg" alt="The question before a workflow from outside runs: it will contact api.example.com, the host of the address in variable API_URL, and sends the file they-have-seen-us.png, with Cancel and Run">
</p>

The question belongs to the window. `graft run <file>` sends without asking, as it does for every side-effect node, and reads the files
the workflow names; those outside the workflow's folder are listed on stderr before the run. A run an agent starts over
MCP asks first under "Agent actions" ([approvals](mcp.md#approvals)); both still send a secret only to its sites.

This is separate from "Only send to": that decides where a secret may go whatever the workflow says; the question tells you
where a workflow you did not write will send its pictures.

## Only send to

Every secret names the sites it is for: a host (`api.example.com`), a host and port (`localhost:3000`) or an
address (its host is used). Graft refuses to send the secret anywhere else, before anything leaves the machine, and
does not follow redirects for these requests. A secret without a site is never sent.

## What keeps only the name

The workflow file, pictures saved with their workflow, run manifests, the cache, the effects ledger, logs, errors and
everything an agent sees over MCP hold the variable's name, never a secret's value. If a server repeats the key in
its answer or its error, Graft shows `[NAME]` in its place.

Graft never reads the system's own environment variables for this: a workflow from a stranger could otherwise ask for
`AWS_SECRET_ACCESS_KEY`.

## When a variable is missing

A Variable node whose name nothing is stored under stops the run with "API_KEY is not set. Add it in
Preferences > Variables." A secret marked Secret but without a saved value reads the same. The error in the Queue has a
button, "Add API_KEY in Preferences…", that opens the dialog to add it in Preferences > Variables with that name already typed.

## Known limits

- Only plain keys: no OAuth, logins, cookies or sessions.
- Runs that Isekai Core starts itself (its Generation page) speak ComfyUI's API; Graft cannot receive them.
- A headless Graft without a keychain cannot read secrets.
