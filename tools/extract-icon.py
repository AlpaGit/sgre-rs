#!/usr/bin/env python3
"""Extracts the game's icon from the user's own sgre_steam.exe, for the web page and the APK.

The icon belongs to the game: it is read from the user's copy when a pack or an APK is made,
and never stored in this repository. Python's standard library only.

    python tools/extract-icon.py <game-dir or sgre_steam.exe> <out-dir>

Writes <out-dir>/favicon.ico, every image of the exe's first icon group as they are, and
<out-dir>/favicon.png, the largest of them as a straight (top-down RGBA) PNG.
"""

import argparse
import struct
import sys
import zlib
from pathlib import Path

RT_ICON = 3
RT_GROUP_ICON = 14
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_EXE_NAME = "sgre_steam.exe"


class IconError(Exception):
    pass


def resource_tree(exe):
    """{type: {name: data of its first language}} from the PE's resource section."""
    if exe[:2] != b"MZ":
        raise IconError("not a Windows executable")
    pe = struct.unpack_from("<I", exe, 0x3C)[0]
    if exe[pe:pe + 4] != b"PE\0\0":
        raise IconError("not a PE executable")
    sections, optional_size = struct.unpack_from("<H12xH", exe, pe + 6)
    optional = pe + 24
    magic = struct.unpack_from("<H", exe, optional)[0]
    directories = optional + {0x10B: 96, 0x20B: 112}.get(magic, -1)
    if directories < optional:
        raise IconError(f"unknown optional header {magic:#x}")
    resources_rva = struct.unpack_from("<I", exe, directories + 2 * 8)[0]
    if resources_rva == 0:
        raise IconError("no resources")
    table = optional + optional_size
    spans = []
    for i in range(sections):
        virtual_size, address, raw_size, raw = struct.unpack_from("<4I", exe, table + 40 * i + 8)
        spans.append((address, max(virtual_size, raw_size), raw))

    def offset(rva):
        for address, size, raw in spans:
            if address <= rva < address + size:
                return rva - address + raw
        raise IconError(f"address {rva:#x} is in no section")

    base = offset(resources_rva)

    def entries(directory):
        named, numbered = struct.unpack_from("<12xHH", exe, base + directory)
        for i in range(named + numbered):
            name, target = struct.unpack_from("<II", exe, base + directory + 16 + 8 * i)
            yield (name if name < 0x80000000 else f"name@{name & 0x7FFFFFFF:#x}"), target

    def first_leaf(target):
        while target & 0x80000000:
            target = next(entries(target & 0x7FFFFFFF))[1]
        rva, size = struct.unpack_from("<II", exe, base + target)
        start = offset(rva)
        return exe[start:start + size]

    tree = {}
    for kind, types in entries(0):
        if kind in (RT_ICON, RT_GROUP_ICON) and types & 0x80000000:
            tree[kind] = {name: first_leaf(target) for name, target in entries(types & 0x7FFFFFFF)}
    return tree


def icon_images(exe):
    """[(width, height, colors, planes, bits, data)] of the first icon group, in its order."""
    tree = resource_tree(exe)
    groups, icons = tree.get(RT_GROUP_ICON), tree.get(RT_ICON, {})
    if not groups:
        raise IconError("no icon group")
    group = next(iter(groups.values()))
    reserved, kind, count = struct.unpack_from("<3H", group)
    if (reserved, kind) != (0, 1):
        raise IconError("malformed icon group")
    images = []
    for i in range(count):
        width, height, colors, _, planes, bits, _, ident = struct.unpack_from(
            "<4B2HIH", group, 6 + 14 * i
        )
        if ident not in icons:
            raise IconError(f"icon group names a missing icon {ident}")
        images.append((width or 256, height or 256, colors, planes, bits, icons[ident]))
    return images


def ico(images):
    """An .ico file holding the images as they are (DIB or PNG)."""
    header = struct.pack("<3H", 0, 1, len(images))
    directory, data = b"", b""
    start = len(header) + 16 * len(images)
    for width, height, colors, planes, bits, image in images:
        directory += struct.pack(
            "<4B2H2I",
            width % 256,
            height % 256,
            colors,
            0,
            planes,
            bits,
            len(image),
            start + len(data),
        )
        data += image
    return header + directory + data


def rgba(image):
    """(width, height, top-down RGBA rows) of an icon's DIB: bottom-up BGR(A), with an AND
    mask after it, and a height that counts both."""
    size, width, height, _, bits, compression = struct.unpack_from("<IiiHHI", image)
    height //= 2
    if compression != 0 or bits not in (24, 32):
        raise IconError(f"unsupported icon image: {bits} bits, compression {compression}")
    stride = (width * bits // 8 + 3) & ~3
    mask_stride = ((width + 31) // 32) * 4
    pixels = size
    mask = pixels + stride * height
    if len(image) < mask + (mask_stride * height if bits == 24 else 0):
        raise IconError("truncated icon image")
    step = bits // 8
    # A 32-bit image without any alpha relies on the AND mask, like a 24-bit one.
    alpha = bits == 32 and any(image[pixels + 3:mask:4])
    rows = []
    for y in range(height):
        source = height - 1 - y
        row = bytearray(width * 4)
        line = image[pixels + source * stride:pixels + source * stride + width * step]
        row[0::4] = line[2::step]
        row[1::4] = line[1::step]
        row[2::4] = line[0::step]
        if alpha:
            row[3::4] = line[3::4]
        else:
            bits_row = image[mask + source * mask_stride:mask + (source + 1) * mask_stride]
            row[3::4] = bytes(0 if bits_row[x // 8] >> (7 - x % 8) & 1 else 255 for x in range(width))
        rows.append(bytes(row))
    return width, height, rows


def png(width, height, rows):
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    raw = b"".join(b"\0" + row for row in rows)
    return (
        PNG_SIGNATURE
        + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def main():
    parser = argparse.ArgumentParser(
        description=f"Extracts the game's icon from the user's own {DEFAULT_EXE_NAME}."
    )
    parser.add_argument("game", type=Path, help=f"the game's folder, or its {DEFAULT_EXE_NAME}")
    parser.add_argument("out", type=Path, help="where favicon.ico and favicon.png go")
    args = parser.parse_args()
    exe_path = args.game / DEFAULT_EXE_NAME if args.game.is_dir() else args.game
    try:
        images = icon_images(exe_path.read_bytes())
        largest = max(images, key=lambda image: (image[0] * image[1], image[4]))[5]
        favicon_png = largest if largest.startswith(PNG_SIGNATURE) else png(*rgba(largest))
    except (OSError, IconError, struct.error) as error:
        sys.exit(f"{exe_path}: {error}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "favicon.ico").write_bytes(ico(images))
    (args.out / "favicon.png").write_bytes(favicon_png)
    sizes = ", ".join(f"{w}x{h}" for w, h, *_ in images)
    print(f"{args.out / 'favicon.ico'} ({sizes}) and favicon.png")


if __name__ == "__main__":
    main()
