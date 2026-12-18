# Variable

A value from Preferences > Variables, by its NAME. A plain variable gives its text on Text; a secret gives a Secret on Secret, which fits only the Secret inputs of HTTP request and Upload to object storage. Only the name is kept in the workflow, its files and its records; a secret's value is read from the system keychain at the moment a request is sent, and only to the sites its "Only send to" names.

## Inputs

- **name** (`String`, default ""): The variable's NAME, as in Preferences > Variables (ISEKAI_URL, ISEKAI_KEY). A name nothing is stored under stops the run with "NAME is not set".

## Outputs

- **Text** (`String`): A plain variable's value (empty for a secret).
- **Secret** (`Opaque<graft.secret>`): A secret, by name. It connects to Key, Access key and Secret key only, never to a text, preview, save or prompt input.

Graft never reads the system's own environment variables: a workflow someone else made cannot ask for one. The Variables and secrets page of the documentation (docs/variables.md) has the whole story.

Node type `graft.std@1.0/Variable`, category `publish`.
