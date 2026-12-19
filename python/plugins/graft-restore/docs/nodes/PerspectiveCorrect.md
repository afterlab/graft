# Perspective correct

Flatten a tilted rectangle (a document, a screen, a building face) to a straight-on view. Give its four corners as fractions of the image (0,0 is the top-left of the picture, 1,1 the bottom-right), clockwise from the top-left corner. The result is the rectangle only. With `auto` size the width is the longer of the top and bottom edges and the height follows from the true shape of the rectangle, which the four corners reveal when the picture was taken by an ordinary camera (a page photographed at an angle comes out with the page's own proportions); where they do not, the longer of the left and right edges. custom takes width and height. The mask is 1 where the source existed (corners outside the picture leave 0).

## Inputs

- **image** (`Image`)
- **Top-left X** (`Float`, default 0.1)
- **Top-left Y** (`Float`, default 0.1)
- **Top-right X** (`Float`, default 0.9)
- **Top-right Y** (`Float`, default 0.1)
- **Bottom-right X** (`Float`, default 0.9)
- **Bottom-right Y** (`Float`, default 0.9)
- **Bottom-left X** (`Float`, default 0.1)
- **Bottom-left Y** (`Float`, default 0.9)
- **size** (`String`, default auto)
- **width** (`Int`, default 1024): Used when size is custom.
- **height** (`Int`, default 1024): Used when size is custom.
- **method** (`String`, default bicubic, advanced)

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.restore@1.0/PerspectiveCorrect`, category `restore/perspective`.
