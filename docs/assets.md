# Assets

An asset is a name with files behind it: a character with a face, a body, a side view and a voice; a place; an object; a style; a song; a text
you use in many prompts. You make it once. After that **@name in a prompt** gives the model its files, in every workflow.

Assets stay on this PC, and their names are not written to the log. Graft sends them nowhere by itself; what an outside program may see is asked first
([what goes to it](outside-agents.md#what-of-your-assets-goes-to-it)).

A workflow from someone else that sends to a site asks before its first run, and names an asset of yours that goes there.

- [Make your first one](#make-your-first-one)
- [Use it in a prompt](#use-it-in-a-prompt)
- [What each model does with it](#what-each-model-does-with-it)
- [The Asset node](#the-asset-node)
- [Change, rename, delete](#change-rename-delete)
- [Another PC, and sharing](#another-pc-and-sharing)
- [Where the files are](#where-the-files-are)
- [From the command line](#from-the-command-line)

The buttons and keys of the tab are in [The window](window.md#assets).

## Make your first one

1. Open Window > Assets and drop the files of a character on it, for example `mira-face.png`, `mira-side.png` and `mira-voice.wav`. Or press **Add asset**.
2. Look at what Graft took from the file names: the name (`mira`) and a label for each file (face, side, voice). Put the most important file
   first: a model that takes fewer files gets the first ones.
3. Write a **description** ("a woman with short grey hair and a green raincoat") if models that read only words should know it too, and under
   **Call it in a prompt** the words for it in a sentence ("the woman").
4. Press **Save**.

A result becomes an asset with a right click: **Save as Asset…**, or **Add to Asset** for one you have.

A name has letters, digits and _ in any language, up to 40, and no spaces. Capitals make no difference.

## Use it in a prompt

Type **@**, choose the asset, and write on: `@mira walks along the quay at dusk`. Under the prompt a chip says what the model gets
("3 pictures, voice · Picture 1 to 3, Audio 1"). **What the model gets** shows the text and the files exactly as they are sent.

| You write | What it does |
|---|---|
| `@mira` | All its files this model takes, in the asset's order |
| `@mira.face` | Only the file with this label |
| `(@mira:1.2)` | A weight, as on any word |
| `{@mira\|@tom}` | One of the two is drawn, and only that one is sent |
| `@intro`, a text | Its text stands there |
| `\@mira` | The word, not the asset |

Names work in text nodes, wildcards and templates that lead to a prompt too. A text that a model writes during the run is not searched for names.

## What each model does with it

| Model | What it gets |
|---|---|
| MiniMax H3 (Ref2VA) | Up to 9 pictures, 3 videos and 3 sounds, 12 in all. The voice is used only together with a picture or a video |
| Qwen-Image-Edit, Qwen-Image 2.1 edit, H3-Image edit, SenseNova, Krea 2 edit, TaoMate | Pictures, in the sockets of the prompt node |
| FLUX.2, FLUX 3, FLUX.1 Kontext, Ideogram 4.6, MOSS-Image | Pictures, as reference latents after the prompt node |
| Wan with references (MAGREF, HuMo, VACE, SCAIL-2, Animate, S2V, InfiniteTalk, Fun Control) | Pictures or sounds in the sockets that are free; the prompt gets its words |
| Speech nodes | `@mira` at the very start of the text chooses the voice |
| All others, such as SDXL, Anima and Z-Image | The description, as words |

A LoRA you added to the asset is loaded with its trigger words when it fits the model. SDXL, Anima and Z-Image have no references, so a LoRA is the way
to a true likeness there.

When a model takes fewer files than there are, each asset gets one first, and the chip says which ones stay out. When an asset would get none, the
run does not start and says how many are needed.

## The Asset node

**Use** on a card, or a card dropped on the canvas, makes a node with a socket for each kind the asset has, and one for the whole of it. Use it where
there is no prompt: a control picture, a first frame, a mask, the voice of a speech node.

On **References** of MiniMax H3's prompt node, drop the asset on the socket, or choose **From Assets…** in the socket's menu: the node in
between, **MiniMax H3 References of an Asset**, is added for you. An asset that is wired and named in the prompt is sent once.

## Change, rename, delete

- **Edit** and Save make a new version. A workflow keeps the version it was made with; after Save, **Update them** brings the open ones along.
- **Rename** breaks nothing. Workflows hold the asset itself, and their chip says what it is called now.
- **Delete** asks when a workflow uses the asset. Undo takes it back, and **Deleted** keeps it for 30 days.
- A result you saved as an asset is a copy. Deleting the output does not touch it.

## Another PC, and sharing

File > Export Workflow… asks which assets go along. Of the others, the workflow carries only the name and the fingerprints of the files, and the PC
that opens it says "@mira is not on this PC" with **Import…**, **Choose another…** and **Write as plain words**. The run does not start until that is settled.

To take assets along on their own, tick them and choose **Export…**: one `.assets.zip`. **Import…** shows what is inside first. The same asset gets
the new versions and loses none; another one of the same name is offered as `mira_2`. LoRAs are never in the file, only their names.

A workflow with assets opens in Graft 0.1.4 and can be saved there without losing them, but 0.1.4 does not know Asset nodes and reads @mira as a word.

## Where the files are

In `assets` in the [data folder](troubleshooting.md#where-things-are), as ordinary files, one folder for each asset. Copy that folder to back them up, while
Graft is closed. With **Keep where it is** a large file stays in its place and the asset points to it; if it is moved, **Find file…** on the
asset's page points to the new place.

## From the command line

```sh
graft assets add mira-face.png mira-voice.wav --name mira --label face --label voice
graft assets list --kind character
graft assets show mira
graft assets export mira harbour -o friends.assets.zip
graft assets import friends.assets.zip
graft run portrait.graft --input prompt="@mira in the rain"
graft validate portrait.graft
```

`graft validate` says what each name becomes. `graft graph export` wants to know about assets: `--assets include` or `--assets leave-out`.
Agents use the same library ([MCP](mcp.md#your-assets)).
