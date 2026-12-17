# HTTP request

Sends one request to a web API: a file as a form (one request per file, in order), JSON or text. Sign-in with a Bearer key, a key in a header of your choice, or a user and password; the key is a Secret from a Variable. Redirects are not followed. Pictures go without their metadata (the workflow and prompt Graft writes into them) unless Strip metadata is off. Retried only when no connection was made or the server says too many requests (429, waiting as long as it asks); never after a timeout.

## Inputs

- **Address** (`String`, default ""): https://example.com, typed or from a Variable's Text.
- **path** (`String`, default ""): Added to the address: /api/upload.
- **method** (`String`, default "POST"): GET, POST, PUT, PATCH or DELETE.
- **Sign-in** (`String`, default "none"): none; bearer: Authorization: Bearer <key>; header: the key in the header named below; basic: user and password.
- **Key** (`Opaque<graft.secret>`, optional): The key or password the sign-in sends: a Variable's Secret. Graft refuses, before anything is sent, to send it to a site its "Only send to" does not name.
- **Header name** (`String`, default "", advanced): For sign-in header: X-API-Key.
- **user** (`String`, default "", advanced): For sign-in basic.
- **file** (`File<*/*>`, optional): The file to send (a list sends one request per file, in order).
- **File field** (`String`, default "file", advanced): The form field the file goes in.
- **fields** (`String`, default "[]"): The rows: `[{"name": "title", "value": "Sunset", "kind": "text"}]`. kind text, yes-no (true / false) or list ("a, b, c" becomes ["a","b","c"]). A value {0} takes the wired value 0.
- **values** (`String`): Wired values for the rows: {0}, {1} … The "Add value" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up.
- **body** (`String`, default "form"): form: the rows and the file as a multipart form; json: the template, or an object of the rows; text: the template; none.
- **template** (`String`, default ""): JSON or text body; {name} places take the row of that name (JSON-escaped in a JSON body).
- **headers** (`String`, default "", advanced): Extra headers, one per line: Name: value.
- **timeout** (`Int`, default 60, advanced): Seconds for the whole request.
- **strip_metadata** (`Bool`, default true): Send PNG, JPEG and WebP files without their metadata (the saved file keeps it).
- **On error** (`String`, default "stop"): stop: the run stops with the server's message; continue: ok is false.

## Outputs

- **ok** (`Bool`): The server answered 200 to 299.
- **status** (`Int`): The answer's status (0 when no answer came).
- **text** (`String`): A text or JSON answer (read values out of it with JSON value).
- **file** (`File<*/*>`): The answer saved as a file in the session folder.

## The form a server sees

With body form, the rows come first in their order, then the file, as a browser sends a form. Isekai Core's upload, for example, takes:

| Row | Value | Kind |
|---|---|---|
| title | Sunset | text |
| tags | sunset, sea | list (sent as ["sunset","sea"]) |
| isMature | no | yes-no |
| isAiGenerated | yes | yes-no |
| reviewPolicy | manual_review | text |

Address `ISEKAI_URL` (a Variable), path `/api/comfyui/upload`, Sign-in bearer with Key `ISEKAI_KEY` (a secret whose "Only send to" is the Isekai host).

## A JSON body

With body json and a template, a place `{prompt}` (or `"{prompt}"`) becomes the row's value as JSON, quotes and escapes included: `{"messages": [{"role": "user", "content": {prompt}}]}`. Braces that do not name a row stay as written.

## When it is sent again

Only when no connection could be made (twice more, after 2 and 4 s) or when the server answers 429 (up to three times, waiting as long as its Retry-After says, at most 15 minutes; the wait shows on the node and in the queue, and Cancel stops it). Never after a timeout: the server may have taken the request, and many APIs (Isekai Core among them) have no protection against a second copy. A run that already sent the same request successfully is not sent again: the effects ledger skips it.

Node type `graft.std@1.0/HttpRequest`, category `publish`.
