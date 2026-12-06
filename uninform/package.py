"""
Inform 7 project bundle packager and exporter.

Generates standard Inform 7 IDE project bundles (<Name>.inform) and materials (<Name>.materials)
containing decompiled source text, UUID, settings, cover art, and multimedia assets.
"""

from pathlib import Path
import re
from typing import Optional, Tuple, Union
import uuid

from uninform.blorb import BlorbPackage, detect_image_extension
from uninform.codegen import decompile_to_source
from uninform.model import WorldModel


UUID_REGEX = re.compile(
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"
)

UUID_BYTES_REGEX = re.compile(
    rb"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"
)


def sanitize_project_name(title: str) -> str:
    """Sanitize a story title for use as a filesystem directory name."""
    if not title:
        return "Story"
    # Remove characters forbidden in filenames across Linux, macOS, and Windows
    sanitized = re.sub(r'[\\/*?:"<>|]', "", title).strip()
    sanitized = re.sub(r'\s+', " ", sanitized)
    sanitized = sanitized.strip(". ")
    if not sanitized or sanitized.lower() in ("untitled", ""):
        return "Story"
    return sanitized


def extract_uuid(model: WorldModel, story_data: Optional[bytes] = None) -> str:
    """Extract or generate standard IFID UUID string for Inform 7 story."""
    # 1. Check model metadata
    if model.metadata and model.metadata.ifid:
        raw_ifid = model.metadata.ifid.strip()
        m = UUID_REGEX.search(raw_ifid)
        if m:
            return m.group(0).upper()
        clean = raw_ifid.removeprefix("UUID://").removesuffix("//").strip()
        if clean:
            return clean

    # 2. Check story data binary for embedded UUID pattern
    if story_data:
        m = UUID_BYTES_REGEX.search(story_data)
        if m:
            return m.group(0).decode("ascii", errors="replace").upper()

    # 3. Generate a fresh UUID v4
    return str(uuid.uuid4()).upper()


def generate_settings_plist(
    target_format: str = "glulx",
    compiler_version: str = "6M62"
) -> str:
    """Generate standard Inform 7 Settings.plist XML."""
    fmt = target_format.lower().strip()
    if fmt in ("z8", "zcode", "zcode8", "version 8", "v8"):
        format_val = "Version 8"
        output_val = "Inform 6"
    elif fmt in ("z5", "zcode5", "version 5", "v5"):
        format_val = "Version 5"
        output_val = "Inform 6"
    else:
        format_val = "Glulx"
        output_val = "Glulx"

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>IFCompilerVersion</key>
	<string>{compiler_version}</string>
	<key>IFFormat</key>
	<string>{format_val}</string>
	<key>IFOutput</key>
	<string>{output_val}</string>
</dict>
</plist>
"""


def count_bundle_assets(materials_dir: Optional[Path]) -> int:
    """Recursively count extracted multimedia asset files in materials bundle."""
    if not materials_dir or not materials_dir.is_dir():
        return 0
    return sum(1 for p in materials_dir.rglob("*") if p.is_file())


def export_project_bundle(
    model: WorldModel,
    output_path: Union[str, Path],
    blorb_pkg: Optional[BlorbPackage] = None,
    target_format: Optional[str] = None,
    include_headings: bool = True,
    project_name: Optional[str] = None,
    compiler_version: str = "6M62"
) -> Tuple[Path, Optional[Path]]:
    """Export complete standalone Inform 7 project bundle (.inform and .materials).

    Parameters:
        model: Decompiled WorldModel.
        output_path: Destination directory or bundle path.
            If ends with .inform, uses that exact path.
            Otherwise creates <ProjectName>.inform and <ProjectName>.materials inside output_path.
        blorb_pkg: Optional BlorbPackage containing cover image and multimedia resources.
        target_format: 'glulx', 'z8', 'z5', etc. Defaults to blorb package format or glulx.
        include_headings: Whether to generate Chapter and Section headings in story.ni.
        project_name: Optional explicit project name.
        compiler_version: Inform 7 compiler version (default: '6M62').

    Returns:
        (inform_bundle_path, materials_bundle_path_or_None)
    """
    out_p = Path(output_path)

    # Resolve blorb_pkg from model if attached and not explicitly passed
    if blorb_pkg is None and hasattr(model, "blorb_pkg") and model.blorb_pkg:
        blorb_pkg = model.blorb_pkg

    # Determine project name and bundle directory paths
    if out_p.suffix.lower() == ".inform":
        inform_dir = out_p
        proj_name = out_p.stem
        parent_dir = out_p.parent
    else:
        proj_name = project_name or sanitize_project_name(model.metadata.title)
        inform_dir = out_p / f"{proj_name}.inform"
        parent_dir = out_p

    materials_dir = parent_dir / f"{proj_name}.materials"

    # 1. Create .inform directory structure
    source_dir = inform_dir / "Source"
    source_dir.mkdir(parents=True, exist_ok=True)

    # 2. Generate and write Source/story.ni
    source_text = decompile_to_source(model, include_headings=include_headings)
    story_ni = source_dir / "story.ni"
    story_ni.write_text(source_text, encoding="utf-8")

    # 3. Write uuid.txt
    story_data = blorb_pkg.story_data if blorb_pkg else None
    uuid_str = extract_uuid(model, story_data)
    uuid_file = inform_dir / "uuid.txt"
    uuid_file.write_text(f"{uuid_str}\n", encoding="utf-8")

    # 4. Write Settings.plist
    if not target_format:
        if blorb_pkg and blorb_pkg.story_format == "zcode":
            target_format = "z8"
        else:
            target_format = "glulx"

    plist_text = generate_settings_plist(target_format=target_format, compiler_version=compiler_version)
    plist_file = inform_dir / "Settings.plist"
    plist_file.write_text(plist_text, encoding="utf-8")

    # 5. Extract and organize materials if available
    has_materials = False
    if blorb_pkg:
        # Cover image
        if blorb_pkg.cover_image:
            has_materials = True
            materials_dir.mkdir(parents=True, exist_ok=True)
            cover_ext = detect_image_extension(blorb_pkg.cover_image)
            cover_file = materials_dir / f"Cover{cover_ext}"
            cover_file.write_bytes(blorb_pkg.cover_image)

        # Resources (Figures, Sounds, Data)
        if blorb_pkg.resources:
            for res in blorb_pkg.resources:
                if res.is_picture:
                    has_materials = True
                    figures_dir = materials_dir / "Figures"
                    figures_dir.mkdir(parents=True, exist_ok=True)
                    fig_ext = res.extension
                    fig_file = figures_dir / f"Figure {res.number}{fig_ext}"
                    fig_file.write_bytes(res.data)
                elif res.is_sound:
                    has_materials = True
                    sounds_dir = materials_dir / "Sounds"
                    sounds_dir.mkdir(parents=True, exist_ok=True)
                    snd_file = sounds_dir / f"Sound {res.number}{res.extension}"
                    snd_file.write_bytes(res.data)
                elif res.is_data:
                    has_materials = True
                    data_dir = materials_dir / "Data"
                    data_dir.mkdir(parents=True, exist_ok=True)
                    dat_file = data_dir / f"Data {res.number}.dat"
                    dat_file.write_bytes(res.data)

    return (inform_dir, materials_dir if has_materials else None)
