"""
Blorb file format parser and extractor.

Blorb is an IFF (Electronic Arts 85 Interchange File Format) container
used to package Interactive Fiction story files with metadata, images, and sound.
"""

from dataclasses import dataclass, field
import struct
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET


CHUNK_TYPE_EXTENSIONS = {
    "PNG ": ".png",
    "JPEG": ".jpg",
    "JPG ": ".jpg",
    "OGGV": ".ogg",
    "AIFF": ".aiff",
    "MIDI": ".mid",
    "MOD ": ".mod",
    "MP3 ": ".mp3",
    "SONG": ".mod",
    "RECT": ".rect",
    "GLUL": ".ulx",
    "ZCOD": ".z8",
}


def get_resource_extension(chunk_type: str, usage: str = "") -> str:
    """Return standard file extension for a Blorb chunk type or usage."""
    if chunk_type in CHUNK_TYPE_EXTENSIONS:
        return CHUNK_TYPE_EXTENSIONS[chunk_type]
    clean_type = chunk_type.strip()
    for k, v in CHUNK_TYPE_EXTENSIONS.items():
        if clean_type == k.strip():
            return v
    if usage == "Pict":
        return ".png"
    elif usage == "Snd ":
        return ".ogg"
    return ".dat"


def detect_image_extension(data: bytes) -> str:
    """Detect image file extension from data magic bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    elif data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    elif data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return ".gif"
    return ".jpg"


@dataclass
class BlorbResource:
    usage: str
    number: int
    offset: int
    length: int
    chunk_type: str
    data: bytes = field(repr=False)
    description: Optional[str] = None

    @property
    def extension(self) -> str:
        """Return file extension with dot (e.g. '.jpg', '.png', '.ogg', '.aiff')."""
        if self.chunk_type == "FORM" and len(self.data) >= 12 and self.data[8:12] in (b"AIFF", b"AIFC"):
            return ".aiff"
        return get_resource_extension(self.chunk_type, self.usage)

    @property
    def is_picture(self) -> bool:
        return self.usage == "Pict"

    @property
    def is_sound(self) -> bool:
        return self.usage == "Snd "

    @property
    def is_data(self) -> bool:
        return self.usage == "Data"

    @property
    def is_executable(self) -> bool:
        return self.usage == "Exec"


@dataclass
class BlorbPackage:
    story_data: bytes = field(repr=False)
    story_format: str  # 'glulx' or 'zcode'
    metadata: Dict[str, str] = field(default_factory=dict)
    cover_image: Optional[bytes] = field(default=None, repr=False)
    resources: List[BlorbResource] = field(default_factory=list)
    frontispiece_num: Optional[int] = None
    resource_descriptions: Dict[Tuple[str, int], str] = field(default_factory=dict)
    resolution_info: Dict[str, Any] = field(default_factory=dict)


class BlorbError(Exception):
    """Raised when Blorb parsing encounters malformed or unexpected data."""
    pass


def parse_blorb(data: bytes) -> BlorbPackage:
    """Parse a Blorb container file and extract story file, metadata, and resources."""
    if len(data) < 12:
        raise BlorbError("File too small to be a valid Blorb")

    magic, length, ifrs = struct.unpack(">4sI4s", data[:12])
    if magic != b"FORM" or ifrs != b"IFRS":
        raise BlorbError("Not a Blorb file (expected FORM ... IFRS header)")

    # Read chunks
    pos = 12
    chunks: Dict[str, List[tuple[int, bytes]]] = {}
    total_len = min(len(data), length + 8)

    while pos + 8 <= total_len:
        chunk_type = data[pos:pos+4].decode("latin1", errors="replace")
        chunk_len = struct.unpack(">I", data[pos+4:pos+8])[0]
        pos += 8
        chunk_data = data[pos:pos+chunk_len]

        if chunk_type not in chunks:
            chunks[chunk_type] = []
        chunks[chunk_type].append((pos - 8, chunk_data))

        pos += chunk_len
        # IFF chunks are 2-byte aligned
        if chunk_len % 2 == 1:
            pos += 1

    # Extract metadata if present
    metadata: Dict[str, str] = {}
    if "IFmd" in chunks and chunks["IFmd"]:
        xml_data = chunks["IFmd"][0][1].decode("utf-8", errors="replace")
        try:
            root = ET.fromstring(xml_data)
            # Find bibliographic & identification info (handling XML namespaces; avoid <cover><description> clobbering)
            for elem in root.iter():
                tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
                if tag == "bibliographic":
                    for child in elem:
                        ctag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
                        if ctag in ("title", "author", "headline", "genre", "description", "firstpublished"):
                            if child.text and child.text.strip():
                                metadata[ctag] = child.text.strip()
                elif tag == "identification":
                    for child in elem:
                        ctag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
                        if ctag == "ifid" and child.text and child.text.strip():
                            metadata["ifid"] = child.text.strip()
                elif tag == "release":
                    for child in elem:
                        ctag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
                        if ctag == "version" and child.text and child.text.strip() and "release" not in metadata:
                            metadata["release"] = child.text.strip()
            # Fallback if non-standard XML lacks wrapper tags
            if not metadata:
                for elem in root.iter():
                    tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
                    if tag in ("title", "author", "headline", "genre", "description", "ifid", "firstpublished", "release"):
                        if elem.text and elem.text.strip():
                            metadata[tag] = elem.text.strip()
        except ET.ParseError:
            pass

    # Frontispiece (Fspc) chunk - designates cover picture resource number
    frontispiece_num: Optional[int] = None
    if "Fspc" in chunks and chunks["Fspc"]:
        fspc_data = chunks["Fspc"][0][1]
        if len(fspc_data) >= 4:
            frontispiece_num = struct.unpack(">I", fspc_data[:4])[0]

    # Parse all resources from RIdx chunk
    resources: List[BlorbResource] = []
    if "RIdx" in chunks and chunks["RIdx"]:
        ridx_data = chunks["RIdx"][0][1]
        if len(ridx_data) >= 4:
            num_res = struct.unpack(">I", ridx_data[:4])[0]
            for i in range(num_res):
                entry_offset = 4 + i * 12
                if entry_offset + 12 > len(ridx_data):
                    break
                usage, res_num, start_offset = struct.unpack(">4sII", ridx_data[entry_offset:entry_offset+12])
                usage_str = usage.decode("latin1", errors="replace")

                if start_offset + 8 <= len(data):
                    c_type = data[start_offset:start_offset+4].decode("latin1", errors="replace")
                    c_len = struct.unpack(">I", data[start_offset+4:start_offset+8])[0]
                    if c_type == "FORM":
                        # Blorb embeds AIFF as a complete nested FORM chunk; preserve the 8-byte FORM+length header
                        payload = data[start_offset:start_offset+8+c_len]
                    else:
                        payload = data[start_offset+8:start_offset+8+c_len]

                    res = BlorbResource(
                        usage=usage_str,
                        number=res_num,
                        offset=start_offset+8,
                        length=c_len,
                        chunk_type=c_type,
                        data=payload
                    )
                    resources.append(res)

    # Extract executable chunk
    story_data: Optional[bytes] = None
    story_format = "unknown"

    if "GLUL" in chunks and chunks["GLUL"]:
        story_data = chunks["GLUL"][0][1]
        story_format = "glulx"
    elif "ZCOD" in chunks and chunks["ZCOD"]:
        story_data = chunks["ZCOD"][0][1]
        story_format = "zcode"
    elif "EXEC" in chunks and chunks["EXEC"]:
        raw_exec = chunks["EXEC"][0][1]
        if raw_exec.startswith(b"Glul"):
            story_data = raw_exec
            story_format = "glulx"
        else:
            story_data = raw_exec
            story_format = "zcode"

    # Also inspect resources if story_data was not found
    if story_data is None:
        for res in resources:
            if res.usage == "Exec":
                story_data = res.data
                story_format = "glulx" if res.chunk_type == "GLUL" else "zcode"
                break

    if story_data is None:
        raise BlorbError("No executable story file found in Blorb container")

    # Cover image resolution:
    # 1. By Frontispiece resource number if specified
    cover_image: Optional[bytes] = None
    if frontispiece_num is not None:
        for res in resources:
            if res.usage == "Pict" and res.number == frontispiece_num:
                cover_image = res.data
                break

    # 2. Resource number 1 of type Pict
    if cover_image is None:
        for res in resources:
            if res.usage == "Pict" and res.number == 1:
                cover_image = res.data
                break

    # 3. First Pict resource
    if cover_image is None:
        for res in resources:
            if res.usage == "Pict":
                cover_image = res.data
                break

    # 4. Fallback to top-level chunks
    if cover_image is None and "Pict" in chunks and chunks["Pict"]:
        cover_image = chunks["Pict"][0][1]

    # Parse RDes (Resource Description / alt-text) chunk if present
    resource_descriptions: Dict[Tuple[str, int], str] = {}
    if "RDes" in chunks and chunks["RDes"]:
        rdes_data = chunks["RDes"][0][1]
        if len(rdes_data) >= 4:
            n_desc = struct.unpack(">I", rdes_data[:4])[0]
            off = 4
            for _ in range(n_desc):
                if off + 12 > len(rdes_data):
                    break
                u_bytes, r_num, d_len = struct.unpack(">4sII", rdes_data[off:off+12])
                off += 12
                if off + d_len > len(rdes_data):
                    break
                u_str = u_bytes.decode("latin1", errors="replace")
                desc_str = rdes_data[off:off+d_len].decode("utf-8", errors="replace").strip()
                off += d_len
                if desc_str:
                    resource_descriptions[(u_str, r_num)] = desc_str
            for res in resources:
                if (res.usage, res.number) in resource_descriptions:
                    res.description = resource_descriptions[(res.usage, res.number)]

    # Parse Reso (Resolution / image scaling) chunk if present
    resolution_info: Dict[str, Any] = {}
    if "Reso" in chunks and chunks["Reso"]:
        reso_data = chunks["Reso"][0][1]
        if len(reso_data) >= 24:
            px, py, minx, miny, maxx, maxy = struct.unpack(">6I", reso_data[:24])
            entries: Dict[int, Dict[str, int]] = {}
            off = 24
            while off + 28 <= len(reso_data):
                r_num, ratnum, ratden, minnum, minden, maxnum, maxden = struct.unpack(">7I", reso_data[off:off+28])
                entries[r_num] = {
                    "std_ratio": (ratnum, ratden),
                    "min_ratio": (minnum, minden),
                    "max_ratio": (maxnum, maxden),
                }
                off += 28
            resolution_info = {
                "standard_window": (px, py),
                "min_window": (minx, miny),
                "max_window": (maxx, maxy),
                "pictures": entries,
            }

    return BlorbPackage(
        story_data=story_data,
        story_format=story_format,
        metadata=metadata,
        cover_image=cover_image,
        resources=resources,
        frontispiece_num=frontispiece_num,
        resource_descriptions=resource_descriptions,
        resolution_info=resolution_info,
    )


def is_blorb(data: bytes) -> bool:
    """Return True if data starts with Blorb IFF header."""
    return len(data) >= 12 and data[:4] == b"FORM" and data[8:12] == b"IFRS"
