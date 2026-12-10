"""Contact sheet of the images of a folder (or a list): python sheet.py OUT.png W COLS IMG... (each image scaled to
width W, COLS per row, its file name written over it)."""
import sys

from PIL import Image, ImageDraw


def sheet(paths, out, w=420, cols=3):
    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im = im.resize((w, max(1, int(im.height * w / im.width))))
        d = ImageDraw.Draw(im)
        name = str(p).rsplit("/", 1)[-1].rsplit(".", 1)[0]
        d.rectangle((w - 7 * len(name) - 6, 0, w, 12), fill="yellow")
        d.text((w - 7 * len(name) - 3, 0), name, fill="black")
        ims.append(im)
    rows = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    H = sum(max(i.height for i in r) for r in rows)
    m = Image.new("RGB", (w * cols, H), "white")
    y = 0
    for r in rows:
        for j, im in enumerate(r):
            m.paste(im, (j * w, y))
        y += max(i.height for i in r)
    m.save(out)


if __name__ == "__main__":
    sheet(sys.argv[4:], sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
