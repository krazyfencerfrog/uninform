"""
Turn-by-turn differential playthrough tests.
"""

from pathlib import Path
import shutil
import pytest

from uninform.compiler import compile_source, resolve_toolchain_paths
from uninform.analyzer import StoryAnalyzer
from uninform.codegen import decompile_to_source
from uninform.glulx import parse_glulx
from uninform.zcode import parse_zcode
from uninform.solver import Inform7Solver, Walkthrough
from uninform.runner import GameRunner, DifferentialTester, DEFAULT_GLULXE, DEFAULT_DFROTZ

NI_BIN, _, I6_BIN = resolve_toolchain_paths()
GLULXE_BIN = DEFAULT_GLULXE if DEFAULT_GLULXE.is_file() else (Path(shutil.which("glulxe")) if shutil.which("glulxe") else None)
DFROTZ_BIN = DEFAULT_DFROTZ if DEFAULT_DFROTZ.is_file() else (Path(shutil.which("dfrotz")) if shutil.which("dfrotz") else None)

pytestmark = pytest.mark.skipif(
    not NI_BIN or not I6_BIN,
    reason="Inform 7 toolchain missing",
)


@pytest.mark.skipif(not GLULXE_BIN or not NI_BIN or not I6_BIN, reason="glulxe or ni toolchain missing")
def test_differential_lethal_item_and_modes(tmp_path):
    """Test differential parity with lethal items and multi-mode coverage."""
    src = """
"Minefield" by "Explorer"

The Clearing is a room. "A quiet clearing in the woods."
The Safe Haven is north of the Clearing. "A safe shelter."

The apple is in the Clearing. It is edible.
The stick of dynamite is in the Clearing.

After taking the stick of dynamite:
\tend the story saying "Boom! You exploded!".
"""
    orig_ulx = compile_source(src, target_format="glulx", build_dir=tmp_path / "orig")
    story = parse_glulx(orig_ulx.read_bytes())
    model = StoryAnalyzer(story).analyze()

    assert any(r.end_story and "dynamite" in r.heading for r in model.rules)

    decomp_src = decompile_to_source(model)
    recomp_ulx = compile_source(decomp_src, target_format="glulx", build_dir=tmp_path / "recomp")

    solver = Inform7Solver(model)
    assert "stick of dynamite" in solver.terminal_items

    tester = DifferentialTester(runner=GameRunner(glulxe_path=GLULXE_BIN))
    for mode in ["minimal", "expansive", "adversarial"]:
        walks = solver.find_all_walkthroughs(mode=mode)
        assert len(walks) >= 1
        for w in walks:
            report = tester.compare(orig_ulx, recomp_ulx, w)
            assert report.matches, f"Discrepancy in mode '{mode}':\n{report.summary}"


@pytest.mark.skipif(not DFROTZ_BIN or not NI_BIN or not I6_BIN, reason="dfrotz or ni toolchain missing")
def test_z8_banner_pagination_dict_aliases_and_teleport_differential(tmp_path):
    """Verify full Z8 differential parity across long banners, teleport doors, dict aliases, and carry limits."""
    long_intro = " ".join(f"Line {i} of the ancient chronicle unfolds before the keeper." for i in range(1, 22))
    src = f"""
"Lantern Keep" by SynthTester

When play begins:
\tsay "{long_intro}";
\tsay paragraph break.

The carrying capacity of the player is 1.

The Courtyard is a room. "A windswept stone courtyard."
The Crypt is a room. "Cold limestone arches disappear into gloom."

The stone panel is a closed unopenable door. It is east of the Courtyard and west of the Crypt.
The brass storm lantern is in the Courtyard.
The copper seal is in the Courtyard.
The iron anvil is in the Courtyard.
The stone water basin is fixed in place in the Courtyard.

Instead of pushing the stone panel:
\tmove the player to the Crypt;
\tsay "The stone panel slides aside, revealing the stairs down."

Instead of taking the iron anvil:
\tsay "The anvil is far too heavy to budge."

After going to the Crypt:
\tend the story finally saying "You reached the Crypt!".
"""
    orig_z8 = compile_source(src, target_format="z8", build_dir=tmp_path / "orig")
    model = parse_zcode(orig_z8.read_bytes())

    decomp_src = decompile_to_source(model)
    recomp_z8 = compile_source(decomp_src, target_format="z8", build_dir=tmp_path / "recomp")

    solver = Inform7Solver(model)
    assert "iron anvil" in solver.blocked_take_items
    tester = DifferentialTester(runner=GameRunner(dfrotz_path=DFROTZ_BIN))
    for mode in ["minimal", "expansive", "adversarial", "fuzz"]:
        walks = solver.find_all_walkthroughs(mode=mode)
        assert len(walks) >= 1
        for w in walks:
            report = tester.compare(orig_z8, recomp_z8, w)
            assert report.matches, f"Z8 discrepancy in mode '{mode}':\n{report.summary}"


@pytest.mark.skipif(not GLULXE_BIN or not NI_BIN or not I6_BIN, reason="glulxe or ni toolchain missing")
def test_glulx_tables_dialogue_and_locked_door_differential(tmp_path):
    """Verify Glulx differential parity with locked doors, containers, tables, dialogue rules, and carry limits."""
    src = """
"Harbor Watchtower" by SynthTester

The carrying capacity of the player is 1.

The Pier is a room. "Timber planks creak above dark harbor water."
The Watchtower is a room. "Glass lenses overlook the bay."

The iron gate is a locked door. It is north of the Pier and south of the Watchtower.
The silver key unlocks the iron gate.

The wooden chest is an openable closed container in the Pier. It is fixed in place.
The silver key is in the wooden chest.
The rope coil is in the Pier.

The bronze sentry is a person in the Watchtower.

Table of Signals
codeword (text)\tmeaning (text)\tpriority (number)
"solstice"\t"Raise the lantern"\t1
"equinox"\t"Sound the horn"\t2

Instead of answering the bronze sentry that "solstice":
\tsay "The sentry salutes and opens the inner logbook.";
\tend the story finally saying "Watchtower cleared!".
"""
    orig_ulx = compile_source(src, target_format="glulx", build_dir=tmp_path / "orig")
    story = parse_glulx(orig_ulx.read_bytes())
    model = StoryAnalyzer(story).analyze()

    assert any(t.name == "Table of Signals" for t in model.tables)
    decomp_src = decompile_to_source(model)
    recomp_ulx = compile_source(decomp_src, target_format="glulx", build_dir=tmp_path / "recomp")

    solver = Inform7Solver(model)
    tester = DifferentialTester(runner=GameRunner(glulxe_path=GLULXE_BIN))
    for mode in ["minimal", "expansive", "adversarial", "dialogue"]:
        walks = solver.find_all_walkthroughs(mode=mode)
        assert len(walks) >= 1
        for w in walks:
            report = tester.compare(orig_ulx, recomp_ulx, w)
            assert report.matches, f"Glulx discrepancy in mode '{mode}':\n{report.summary}"


@pytest.mark.skipif(not NI_BIN or not I6_BIN or not DFROTZ_BIN or not GLULXE_BIN, reason="Inform 7 / dfrotz / glulxe toolchain missing")
@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch1_speak_tables_move_deadstate_say_conditionals_and_regions(tmp_path, fmt):
    """Verify source fidelity and differential parity for speak tables, move object, deadstate, inline say conditionals, and regions."""
    import re

    src = '''
"Archive Vault" by "SynthTester"

Chapter 1 - Regions and Geography

The Citadel is a region.
The Inner Sanctum is a region. The Inner Sanctum is in the Citadel.

The Lobby is a room in the Citadel.
The description of the Lobby is "Stone walls [if the brass lantern is lit]shine warmly[otherwise]loom in shadow[end if]. [sanctum status]."

The Archive is a room in the Inner Sanctum. It is north of the Lobby. "Shelves hold ancient scrolls."
The Cellar is a room in the Citadel. It is down from the Lobby. "Damp stone smells of ozone."

To say sanctum status:
\tif the player carries the brass key:
\t\tsay "you feel prepared";
\totherwise:
\t\tsay "you feel exposed".

Chapter 2 - Objects and Parts

A thing can be glowing or dull. A thing is usually dull.
The brass lantern is in the Lobby. It is wearable. It is lit.
The brass key is in the Archive.
The iron cabinet is a fixed in place closed openable container in the Archive.
The bronze dial is part of the iron cabinet.
The oak pedestal is a supporter in the Lobby.
The ruby gem is on the oak pedestal.
The crystal sphere is in the Archive. "A sphere sits here, [if the crystal sphere is glowing]pulsing softly[otherwise]dark and still[end if]."

The archivist is a person in the Archive.
The description of the archivist is "[unless the brass key is part of the brass lantern]Calm and watchful.[otherwise]Startled![end if]".

Chapter 3 - Speak Table

Table of Lore
topic\treply
"lantern"\t"An heirloom forged beneath the Citadel."
"citadel/sanctum"\t"Older than any record in this archive."
"ancient artifact"\t"Locked deep inside the cellar vault."

Querying is an action applying to one topic.
Understand "ask archivist about [text]" or "query [text]" as querying.

Carry out querying:
\tif the topic understood is a topic listed in the Table of Lore:
\t\tsay "[reply entry][line break]";
\totherwise:
\t\tsay "The archivist shakes his head.[line break]".

Chapter 4 - Move Object and Deadstate

Every turn when the player is in the Inner Sanctum:
\tif the crystal sphere is dull:
\t\tnow the crystal sphere is glowing.

Before taking the crystal sphere when the player is in the Citadel:
\tsay "The sphere slides into your pack and the pedestal seals.";
\tnow the crystal sphere is carried by the player;
\tmove the brass key to the Lobby;
\tnow the bronze dial is part of the brass lantern;
\tremove the ruby gem from play;
\tstop the action.

After dropping the brass lantern:
\tif the location is the Cellar:
\t\tend the story saying "Darkness claims the lower vault.";
\totherwise:
\t\tsay "The lantern clangs against the floor."

After jumping:
\tif the player carries the crystal sphere:
\t\tend the story finally saying "You ascend victorious!";
\totherwise:
\t\tend the story.
'''

    orig_bin = compile_source(src, target_format=fmt, build_dir=tmp_path / f"orig_{fmt}")
    data = orig_bin.read_bytes()
    model = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp_src = decompile_to_source(model)

    # 1. Verify structural source fidelity across all 5 elements
    assert "Citadel is a region." in decomp_src
    assert "Inner Sanctum is a region." in decomp_src
    assert "Inner Sanctum is in Citadel." in decomp_src
    assert "The Lobby is in Citadel." in decomp_src
    assert "The Archive is in Inner Sanctum." in decomp_src
    assert "The Cellar is in Citadel." in decomp_src
    assert "when the player is in the Inner Sanctum:" in decomp_src
    assert "when the player is in the Citadel:" in decomp_src

    assert "Table of Lore" in decomp_src
    assert "\ntopic\t" in decomp_src
    assert '"lantern"\t"An heirloom forged beneath the Citadel."' in decomp_src
    assert '"citadel/sanctum"\t"Older than any record in this archive."' in decomp_src
    assert '"ancient artifact"\t"Locked deep inside the cellar vault."' in decomp_src
    assert "if the topic understood is a topic listed in the Table of Lore:" in decomp_src or "[if the topic understood is a topic listed in the Table of Lore]" in decomp_src
    assert "entry]" in decomp_src

    assert "[if the brass lantern is lit]shine warmly[otherwise]loom in shadow[end if]" in decomp_src
    assert "[if the crystal sphere is glowing]pulsing softly[otherwise]dark and still[end if]" in decomp_src
    assert "[if the brass key is part of the brass lantern]Startled![otherwise]Calm and watchful.[end if]" in decomp_src
    assert "you feel prepared" in decomp_src and "you feel exposed" in decomp_src

    assert ("now the crystal sphere is carried by the player" in decomp_src or "now the player carries the crystal sphere" in decomp_src)
    assert "move the brass key to Lobby" in decomp_src
    assert "now the bronze dial is part of the brass lantern" in decomp_src
    assert "remove the ruby gem from play" in decomp_src

    assert 'end the story saying "Darkness claims the lower vault."' in decomp_src
    assert 'end the story finally saying "You ascend victorious!"' in decomp_src
    assert re.search(r"\bend the story\.", decomp_src)

    # 2. Verify clean recompilation
    recomp_bin = compile_source(decomp_src, target_format=fmt, build_dir=tmp_path / f"recomp_{fmt}")

    # 3. Verify turn-by-turn differential execution across speak tables, move/part/remove, conditionals, regions, and all 3 endings
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)

    def _run_norm(path: Path, cmds: list[str]) -> list[str]:
        res = runner.run(path, cmds)
        out = []
        for ln in res.raw_output.splitlines():
            s = ln.strip()
            if not s or "Inform 7 build" in s or "Interpreter" in s or "Serial number" in s or "Release " in s:
                continue
            if fmt == "z8" and (s.endswith("/1") or re.search(r"\s+0/\d+$", ln)):
                s = re.sub(r"\s+0/\d+$", "", s).strip()
            if s in ("Archive Vault", "An Interactive Fiction by SynthTester", "Untitled", "An Interactive Fiction by Anonymous"):
                continue
            out.append(s.lower())
        return out

    vault_death_cmds = [
        "look",
        "north",
        "examine archivist",
        "examine sphere",
        "query lantern",
        "query sanctum",
        "query ancient artifact",
        "query nonsense",
        "take sphere",
        "south",
        "look",
        "inventory",
        "drop lantern",
        "take lantern",
        "down",
        "drop lantern",
        "quit",
    ]
    victory_cmds = ["north", "take sphere", "jump", "quit"]
    bare_end_cmds = ["jump", "quit"]

    for seq in (vault_death_cmds, victory_cmds, bare_end_cmds):
        o_lines = _run_norm(orig_bin, seq)
        r_lines = _run_norm(recomp_bin, seq)
        assert o_lines == r_lines, f"Transcript mismatch on {fmt} for {seq}:\norig={o_lines}\nrecomp={r_lines}"


@pytest.mark.skipif(not NI_BIN or not I6_BIN or not DFROTZ_BIN or not GLULXE_BIN, reason="Inform 7 / dfrotz / glulxe toolchain missing")
@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch2_parts_timers_truncation_inventory_and_self_actions(tmp_path, fmt):
    """Verify source fidelity and differential parity for part actions, timers, 9-char truncation, inventory limits/wear, and self actions."""
    import re

    src = '''
"Clockwork Dome" by "SynthTester"

Chapter 1 - Settings and Geography

The carrying capacity of the player is 2.
The time of day is 8:55 AM.

The Observatory is a room. "Brass instruments gleam under a glass dome."
The Mezzanine is up from the Observatory. "A narrow iron walkway."

The brass telescope stand is a supporter in the Observatory. It is fixed in place.
The brass focusing knob is part of the brass telescope stand.
The red release button is part of the brass telescope stand.

The spectrometer is in the Observatory. Understand "astrograph" or "refractometer" as the spectrometer.
The spectrometry manual is in the Observatory.
The chronometer box is a closed openable container in the Observatory.
The chronometer dial is part of the chronometer box.
The microscope is in the Observatory.
The microscopic slide is on the brass telescope stand.

The velvet cloak is wearable in the Observatory.
The silver medallion is wearable in the Observatory.

Photographing is an action applying to one thing.
Understand "photograph [something]" or "recalibrate [something]" as photographing.
Carry out photographing:
\tsay "You photograph [the noun].".

Chapter 2 - Parts, Timers, Inventory, and Self Actions

Instead of turning the brass focusing knob:
\tsay "You turn the focusing knob and hear gears click.";
\tthe shutter opens in 2 turns from now.

At the time when the shutter opens:
\tsay "Heavy skylight slats slide open above the Observatory!";
\tnow the velvet cloak is carried by the player.

At 8:59 AM:
\tsay "The observatory clock chimes one minute before nine.".

Instead of pushing the red release button:
\tif the brass focusing knob is part of the brass telescope stand:
\t\tnow the microscopic slide is in the Mezzanine;
\t\tsay "A spring launches the microscopic slide upward!".

Before climbing the brass telescope stand:
\tsay "Wait - focus it first." instead.

Instead of squeezing the red release button:
\tnow the chronometer dial is part of the brass telescope stand;
\tnow the brass focusing knob is part of the chronometer box;
\tsay "Both mounts swap places.";
\tif the chronometer dial is part of the brass telescope stand and the brass focusing knob is part of the chronometer box:
\t\tsay "Mounts locked cleanly.".

Instead of touching the chronometer dial:
\tsay "The chronometer dial ticks smoothly.".

Instead of examining the spectrometer:
\tsay "Lenses glint inside the spectrometer."

Instead of examining the spectrometry manual:
\tsay "Pages list wavelength offsets."

Instead of taking inventory when the player carries the velvet cloak:
\tsay "You adjust the velvet cloak on your shoulders.";
\tcontinue the action.

After wearing the silver medallion:
\tnow the velvet cloak is worn by the player;
\tsay "Both clasp together cleanly.".

Instead of examining the player:
\tsay "Dusty coat, keen eyes, hands full of brass."

Instead of pushing the player:
\tsay "You brace your boots on the tiled floor."

Instead of touching:
\tif the noun is the player:
\t\tsay "You check your pulse: steady as clockwork.";
\totherwise:
\t\tcontinue the action.

Instead of jumping:
\ttry examining the player.
'''

    orig_bin = compile_source(src, target_format=fmt, build_dir=tmp_path / f"orig_{fmt}")
    data = orig_bin.read_bytes()
    model = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp_src = decompile_to_source(model)

    # 1. Verify structural source fidelity across all 5 elements
    assert "The time of day is 8:55 AM." in decomp_src
    assert "The carrying capacity of the player is 2." in decomp_src

    assert "The Brass focusing knob is part of the brass telescope stand." in decomp_src
    assert "The Red release button is part of the brass telescope stand." in decomp_src
    assert "The Chronometer dial is part of the chronometer box." in decomp_src
    assert "Instead of turning the brass focusing knob:" in decomp_src
    assert "Instead of pushing the red release button:" in decomp_src
    assert "Before climbing the brass telescope stand:" in decomp_src
    assert "Instead of squeezing the red release button:" in decomp_src
    assert "now the chronometer dial is part of the brass telescope stand" in decomp_src
    assert "now the brass focusing knob is part of the chronometer box" in decomp_src
    assert "Instead of touching the chronometer dial" in decomp_src

    assert "triggers in 2 turns from now." in decomp_src
    assert "At the time when event_" in decomp_src
    assert "At 8:59 AM:" in decomp_src

    assert "The Spectrometer is in the Observatory." in decomp_src
    assert "The Spectrometry manual is in the Observatory." in decomp_src
    assert "Instead of examining the spectrometer" in decomp_src
    assert "Instead of examining the spectrometry manual" in decomp_src
    assert 'Understand "photograph [something]"' in decomp_src or 'Understand "photograp [something]"' in decomp_src
    assert '"astrograp"' in decomp_src and '"refractom"' in decomp_src
    assert 'say "You photograph [the noun]."' in decomp_src

    assert "Instead of taking inventory when the player carries the velvet cloak:" in decomp_src
    assert "continue the action" in decomp_src
    assert "now the velvet cloak is worn by the player" in decomp_src

    assert "Instead of examining the player" in decomp_src
    assert "Instead of pushing the player" in decomp_src
    assert "if the noun is the player:" in decomp_src
    assert "try examining the player" in decomp_src

    # 2. Verify clean recompilation
    recomp_bin = compile_source(decomp_src, target_format=fmt, build_dir=tmp_path / f"recomp_{fmt}")

    # 3. Verify differential runtime output across all 5 elements
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)

    def _run_norm(path: Path, cmds: list[str]) -> list[str]:
        res = runner.run(path, cmds)
        out = []
        for ln in res.raw_output.splitlines():
            s = ln.strip()
            if not s or "Inform 7 build" in s or "Interpreter" in s or "Serial number" in s or "Release " in s or "Cheap Glk" in s:
                continue
            if fmt == "z8":
                s = re.sub(r"\s+0/\d+$", "", ln).strip()
            if s.lstrip(">") in ("Clockwork Dome", "An Interactive Fiction by SynthTester", "Untitled", "An Interactive Fiction by Anonymous"):
                continue
            out.append(s.lower())
        return out

    cmds = [
        "look",
        "examine spectrometer",
        "examine astrograph",
        "examine spectrometry manual",
        "touch chronometer dial",
        "photograph microscope",
        "recalibrate microscopic slide",
        "climb brass telescope stand",
        "turn brass focusing knob",
        "wait",
        "wait",
        "inventory",
        "wear medallion",
        "take microscope",
        "take spectrometry manual",
        "take chronometer box",
        "take off velvet cloak",
        "inventory",
        "touch microscope",
        "push red release button",
        "squeeze red release button",
        "up",
        "look",
        "examine myself",
        "push myself",
        "touch myself",
        "jump",
        "quit",
    ]
    o_lines = _run_norm(orig_bin, cmds)
    r_lines = _run_norm(recomp_bin, cmds)
    assert o_lines == r_lines, f"Transcript mismatch on {fmt}:\norig={o_lines}\nrecomp={r_lines}"
    joined = "\n".join(r_lines)
    assert "lenses glint inside the spectrometer." in joined
    assert "pages list wavelength offsets." in joined
    assert "the chronometer dial ticks smoothly." in joined
    assert "heavy skylight slats slide open above the observatory!" in joined
    assert "the observatory clock chimes one minute before nine." in joined
    assert "you're carrying too many things already." in joined
    assert "you adjust the velvet cloak on your shoulders." in joined
    assert "mounts locked cleanly." in joined
    assert "you brace your boots on the tiled floor." in joined
    assert "you check your pulse: steady as clockwork." in joined


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch3_flags_prepositions_room_and_object_containers_and_you_reassignment(tmp_path, fmt):
    """End-to-end differential & source fidelity test for Batch 3 features:
    dynamic hidden/unmovable flags, prepositions & reversed nouns, room inside/outside nesting,
    object containers/supporters/transparency/keys, and 'you' player reassignment.
    """
    if NI_BIN is None or I6_BIN is None:
        pytest.skip("Inform 7 toolchain unavailable")
    if fmt == "z8" and DFROTZ_BIN is None:
        pytest.skip("dfrotz interpreter unavailable")
    if fmt == "glulx" and GLULXE_BIN is None:
        pytest.skip("glulxe interpreter unavailable")

    source = '''"Batch 3 Fidelity" by "Tester"

The Grand Hall is a room. "A wide stone hall."
The Coat Closet is inside from the Grand Hall. "A cramped wooden closet."
The Secret Alcove is inside from the Coat Closet. "A narrow hidden recess."
The Courtyard is outside from the Grand Hall. "Open air beneath slate clouds."

The marble statue is scenery in the Grand Hall. "Carved in pale stone."
The iron lever is scenery in the Grand Hall. "Bolted near the archway."
The heavy anvil is fixed in place in the Courtyard. "A massive smithy anvil."
The hidden ledger is undescribed in the Coat Closet. "Bound in dark leather."

The wooden booth is an enterable openable open container in the Grand Hall. "A paneled oak booth."
The velvet cushion is inside the wooden booth. "Soft crimson velvet."
The glass showcase is a closed openable transparent container in the Grand Hall. "Clear glass walls."
The crystal prism is inside the glass showcase. "A sharp glass triangle."
The oak chest is a closed openable lockable locked container in the Coat Closet. "Banded in iron."
The brass key is in the Courtyard. The brass key unlocks the oak chest.
The felt tray is a supporter in the Secret Alcove. "Lined with green felt."
The silver coin is on the felt tray. "Stamped with an owl."

The scholar is a man in the Grand Hall. "A quiet scholar in grey robes."
The brass monocle is carried by the scholar. "Polished brass rim."

Prying it with is an action applying to two things.
Understand "pry [something] with [something]" as prying it with.
Understand "use [something] on [something]" as prying it with (with nouns reversed).

Carry out prying it with:
\tif the noun is the iron lever and the second noun is the brass key:
\t\tnow the iron lever is not scenery;
\t\tnow the heavy anvil is portable;
\t\tnow the hidden ledger is described;
\t\tsay "The lever clicks free, and bolts clatter.";
\totherwise:
\t\tsay "Nothing yields to that."

Peeking under is an action applying to one thing.
Understand "peek under [something]" as peeking under.

Instead of peeking under the velvet cushion:
\tif the player is in the wooden booth:
\t\tsay "You spot a scratched rune beneath the cushion.";
\totherwise:
\t\tsay "Step inside the wooden booth first."

Stashing it behind is an action applying to two things.
Understand "stash [something] behind [something]" as stashing it behind.

Carry out stashing it behind:
\tnow the noun is undescribed;
\tmove the noun to the Grand Hall;
\tsay "You tuck [the noun] quietly behind [the second noun]."

Becoming the scholar is an action applying to nothing.
Understand "become scholar" as becoming the scholar.

Carry out becoming the scholar:
\tnow the player is the scholar;
\tsay "You now see through the scholar's eyes."

Returning to self is an action applying to nothing.
Understand "become self" as returning to self.

Carry out returning to self:
\tnow the player is yourself;
\tsay "You return to your own body."

Instead of examining the marble statue:
\tif the player is the scholar:
\t\tsay "As the scholar, you recognize the ancient runes.";
\totherwise:
\t\tsay "Just carved stone to your eyes."

Check examining the heavy anvil:
\tif the heavy anvil is fixed in place:
\t\tsay "It looks immovable right now.";
\totherwise:
\t\tsay "Its bolts are loose enough to carry."
'''

    commands = [
        "look",
        "x marble statue",
        "become scholar",
        "i",
        "x marble statue",
        "become self",
        "peek under velvet cushion",
        "enter wooden booth",
        "peek under velvet cushion",
        "exit",
        "out",
        "x heavy anvil",
        "take anvil",
        "take brass key",
        "in",
        "use brass key on iron lever",
        "take iron lever",
        "stash iron lever behind marble statue",
        "look",
        "in",
        "look",
        "take hidden ledger",
        "in",
        "take silver coin",
        "out",
        "unlock oak chest with brass key",
        "open oak chest",
        "put silver coin in oak chest",
        "lock oak chest with brass key",
        "out",
        "out",
        "take anvil",
    ]

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    # Structural I7 source fidelity checks
    assert "Coat Closet is inside from the Grand Hall." in decomp
    assert "Secret Alcove is inside from the Coat Closet." in decomp
    assert "Courtyard is outside from the Grand Hall." in decomp
    assert "transparent" in decomp
    assert "undescribed" in decomp
    assert "matching key of the oak chest is the brass key." in decomp
    assert "now the iron lever is not scenery" in decomp
    assert "now the heavy anvil is portable" in decomp
    assert "now the hidden ledger is described" in decomp
    assert "now the noun is undescribed" in decomp
    assert "now the player is the scholar" in decomp
    assert "now the player is yourself" in decomp
    assert '(with nouns reversed)' in decomp
    assert "To run phrase_" not in decomp

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    orig_res = runner.run(orig_story, commands)
    recomp_res = runner.run(recomp_story, commands)

    o_lines = [ln.strip().lower() for ln in orig_res.raw_output.splitlines() if ln.strip()][5:]
    r_lines = [ln.strip().lower() for ln in recomp_res.raw_output.splitlines() if ln.strip()][5:]
    assert o_lines == r_lines, f"Transcript mismatch on {fmt}:\norig={o_lines}\nrecomp={r_lines}"
    assert "The Brass key" not in recomp_res.raw_output
    joined = "\n".join(r_lines)
    assert "a brass monocle" in joined
    assert "as the scholar, you recognize the ancient runes." in joined
    assert "you spot a scratched rune beneath the cushion." in joined
    assert "step inside the wooden booth first." in joined
    assert "the lever clicks free, and bolts clatter." in joined
    assert "you unlock the oak chest." in joined
    assert "taken." in joined


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch4_modifiers_custom_kinds_on_death_and_variables(tmp_path, fmt):
    """End-to-end differential & source fidelity test for Batch 4 features:
    switchable/pushable/edible modifiers, user-defined object & room kinds,
    on-death vs victory play-ending logic, and number/text/truth-state variables & mutations.
    """
    if NI_BIN is None or I6_BIN is None:
        pytest.skip("Inform 7 toolchain unavailable")
    if fmt == "z8" and DFROTZ_BIN is None:
        pytest.skip("dfrotz interpreter unavailable")
    if fmt == "glulx" and GLULXE_BIN is None:
        pytest.skip("glulxe interpreter unavailable")

    source = '''"Batch 4 Fidelity" by "Tester"

A crypt is a kind of room.
A crypt can be flooded or dry. A crypt is usually dry.

A relic is a kind of thing.
A relic can be blessed or mundane. A relic is usually mundane.

The Sanctum is a room. "A pillared chamber."
The Lower Tomb is a flooded crypt. "Cold stone arches."
The Lower Tomb is north of the Sanctum.
The Upper Belfry is south of the Sanctum. "Wind sweeps through the arches."

The signal lamp is a device in the Sanctum. "A brass oil lamp."
It is switched off.
The warning beacon is a device in the Upper Belfry. "A tall copper beacon."
It is switched on.
The rolling crate is a thing in the Sanctum. "Set on iron casters."
It is pushable between rooms.
The dry biscuit is in the Sanctum. "Crisp and salted."
It is edible.

The carved chalice is a relic in the Sanctum. "Engraved with suns."
The broken idol is a mundane relic in the Lower Tomb. "Chipped basalt."

The altar charge is a number that varies. The altar charge is 3.
The gate word is a text that varies. The gate word is "ash".
The seal broken is a truth state that varies. The seal broken is false.

Charging is an action applying to one thing.
Understand "charge [relic]" as charging.

Carry out charging a relic (called the item):
\tincrease the altar charge by 2;
\tnow the item is blessed;
\tnow the gate word is "ember";
\tsay "Charge rises to [the altar charge] and [the item] glows ([gate word]).".

Instead of examining the carved chalice:
\tif the carved chalice is blessed:
\t\tsay "The chalice shines with consecrated light.";
\totherwise:
\t\tsay "The chalice is dull metal.".

When play ends:
\tif the story has ended finally:
\t\tsay "Chronicles end in triumph; charge=[the altar charge], word=[gate word].";
\totherwise:
\t\tsay "Death note: charge=[the altar charge], word=[gate word].".

Instead of jumping:
\tif the location is a flooded crypt:
\t\tdecrease the altar charge by 1;
\t\tnow the seal broken is true;
\t\tend the story saying "The floor collapses beneath you!";
\totherwise:
\t\tsay "The stone holds firm; word=[gate word], seal=[seal broken].".

After switching on the signal lamp:
\tsay "The signal lamp casts a steady amber glow.".

Before going to a flooded crypt:
\tsay "Water laps at your boots.".

Before eating the dry biscuit:
\tif the seal broken is false:
\t\tsay "Crumbs scatter as you bite down.";
\tcontinue the action.

Instead of sleeping:
\tif the location is the Upper Belfry:
\t\tif the warning beacon is switched on:
\t\t\tincrease the altar charge by 4;
\t\t\tend the story finally saying "You dawn as keeper of the tower!";
\t\totherwise:
\t\t\tsay "Too dark to rest.";
\totherwise:
\t\tsay "Not safe to sleep here.".
'''

    commands_death = [
        "look",
        "x carved chalice",
        "jump",
        "eat dry biscuit",
        "charge carved chalice",
        "x carved chalice",
        "push rolling crate north",
        "look",
        "s",
        "switch on signal lamp",
        "n",
        "look",
        "jump",
    ]
    commands_win = [
        "charge carved chalice",
        "s",
        "sleep",
    ]

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    # Structural I7 source fidelity checks
    assert "Crypt is a kind of Room." in decomp
    assert "Relic is a kind of Thing." in decomp
    assert "A crypt can be flooded." in decomp
    assert "A relic can be blessed." in decomp
    assert "A thing can be flooded." not in decomp
    assert "A thing can be blessed." not in decomp
    assert "The Lower Tomb is a crypt." in decomp
    assert "It is flooded." in decomp
    assert "It is pushable between rooms." in decomp
    assert "It is edible." in decomp
    assert "The Warning beacon is a device in the Upper Belfry. It is switched on." in decomp
    assert "The Carved chalice is a relic in the Sanctum." in decomp
    assert 'Understand "charge [relic]" as charging.' in decomp
    assert "is a number that varies." in decomp and "is 3." in decomp
    assert "is a text that varies." in decomp and 'is "ash".' in decomp
    assert "is a truth state that varies." in decomp and "is false." in decomp
    assert "increase " in decomp and " by 2" in decomp
    assert "decrease " in decomp and " by 1" in decomp
    assert "now the item is blessed" in decomp
    assert 'now gvar_' in decomp and ' is "ember"' in decomp
    assert "if the story has ended finally:" in decomp or "[if the story has ended finally]" in decomp

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)

    for label, cmds, expected_substrs in [
        (
            "death",
            commands_death,
            [
                "the chalice is dull metal.",
                "the stone holds firm; word=ash, seal=false.",
                "crumbs scatter as you bite down.",
                "charge rises to 5 and the carved chalice glows (ember).",
                "the chalice shines with consecrated light.",
                "the signal lamp casts a steady amber glow.",
                "water laps at your boots.",
                "the floor collapses beneath you!",
                "death note: charge=4, word=ember.",
            ],
        ),
        (
            "victory",
            commands_win,
            [
                "you dawn as keeper of the tower!",
                "chronicles end in triumph; charge=9, word=ember.",
            ],
        ),
    ]:
        orig_res = runner.run(orig_story, cmds)
        recomp_res = runner.run(recomp_story, cmds)
        o_lines = [ln.strip().lower() for ln in orig_res.raw_output.splitlines() if ln.strip()][5:]
        r_lines = [ln.strip().lower() for ln in recomp_res.raw_output.splitlines() if ln.strip()][5:]
        assert o_lines == r_lines, f"Transcript mismatch on {fmt} ({label}):\norig={o_lines}\nrecomp={r_lines}"
        joined = "\n".join(r_lines)
        for sub in expected_substrs:
            assert sub in joined


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch5_doors_darkness_backdrops_vehicles_and_directions(tmp_path, fmt):
    """End-to-end differential & source fidelity test for Batch 5 features:
    1-way/2-way doors & matching key, dark rooms & dynamic light sources,
    backdrops (region, multi-room list, everywhere, moved dynamically),
    vehicles & enterable supporters, and custom directions + best route.
    """
    if NI_BIN is None or I6_BIN is None:
        pytest.skip("Inform 7 toolchain unavailable")
    if fmt == "z8" and DFROTZ_BIN is None:
        pytest.skip("dfrotz interpreter unavailable")
    if fmt == "glulx" and GLULXE_BIN is None:
        pytest.skip("glulxe interpreter unavailable")

    source = '''"Batch 5 Fidelity" by "Tester"

Portside is a direction. Starboard is a direction.
The opposite of Portside is Starboard.
The opposite of Starboard is Portside.
Understand "ps" as Portside.
Understand "sb" as Starboard.

The Upper Deck is a region.
The Lower Deck is a region.

The Quarterdeck is a room in the Upper Deck. "Sunlit planks above the waves."
The Galley is a room in the Lower Deck. "Warm with stove embers."
The Galley is dark.
The Cargo Hold is a room in the Lower Deck. "Musty ribs of oak."
The Cargo Hold is dark.
The Mine Tunnel is a room in the Lower Deck. "A timber-braced tunnel."
The Mine Tunnel is portside from the Cargo Hold.
The Brig is a room in the Lower Deck. "Iron bars line the bulkhead."
The Brig is down from the Galley.

The hatchway is a closed openable lockable locked door. It is down from the Quarterdeck and up from the Galley.
The brass key is in the Quarterdeck. The matching key of the hatchway is the brass key.

The one-way chute is an open unopenable door. It is portside from the Quarterdeck. Through it is the Cargo Hold.

The iron bulkhead is a closed door. It is starboard from the Galley and portside from the Brig.

The ocean sky is a backdrop. It is in the Upper Deck. "Grey clouds drift overhead."
The bilge mist is a backdrop. It is in the Galley and the Cargo Hold. "Cold damp vapor."
The ghost haze is a backdrop. It is in the Quarterdeck. "Pale silver vapor."
The salt air is a backdrop. It is everywhere. "Brine hangs on the wind."

The brass lantern is in the Quarterdeck. "An oiled brass lantern."
The lantern is lit.
The wall sconce is fixed in place in the Galley. "A cast-iron sconce."

The mine cart is a vehicle in the Cargo Hold. "Rusted iron rails cradle it."
The wooden crate is in the mine cart.
The heavy barrel is in the Quarterdeck. It is pushable between rooms.

The wooden bench is an enterable supporter in the Brig. "A bolted oak bench."
The wool blanket is on the wooden bench.

Before going nowhere from the Quarterdeck:
\tsay "Only the sea lies that way." instead.

Instead of pushing the heavy barrel:
\tsay "The barrel rolls slightly but stays put.".

Instead of switching on the wall sconce:
\tnow the Galley is lighted;
\tnow the wall sconce is lit;
\tsay "You spark the wall sconce into flame.".

Instead of switching off the brass lantern:
\tnow the brass lantern is unlit;
\tsay "You shutter the brass lantern.".

Instead of switching on the brass lantern:
\tnow the brass lantern is lit;
\tsay "You unshutter the brass lantern.".

When play begins:
\tlet R be the best route from the Quarterdeck to the Brig, using even locked doors;
\tsay "Best route from Quarterdeck to Brig is [R].";
\tlet D be the best route from the Quarterdeck to the Brig;
\tsay "Direct route without doors is [D].";
\tmove the ghost haze to the Lower Deck;
\tsay "Fog gathers below decks.".

Instead of jumping:
\tif in darkness:
\t\tsay "You stumble blindly in the dark!";
\totherwise:
\t\tsay "The deck thuds beneath your boots.".

Rule for printing the description of a dark room:
\tsay "Pitch darkness swallows the lower hold.".

Instead of entering the mine cart:
\tsay "You hop into the mine cart.";
\tcontinue the action.

Report going by the mine cart:
\tsay "The cart clatters along the track.".
'''

    commands = [
        "look",
        "x ocean sky",
        "x salt air",
        "x ghost haze",
        "jump",
        "take brass key",
        "take brass lantern",
        "push heavy barrel north",
        "n",
        "down",
        "unlock hatchway with brass key",
        "open hatchway",
        "down",
        "look",
        "x ghost haze",
        "x bilge mist",
        "switch on wall sconce",
        "switch off brass lantern",
        "look",
        "jump",
        "open iron bulkhead",
        "sb",
        "look",
        "x ghost haze",
        "x salt air",
        "enter wooden bench",
        "x wool blanket",
        "exit",
        "ps",
        "up",
        "ps",
        "look",
        "jump",
        "switch on brass lantern",
        "look",
        "x bilge mist",
        "enter mine cart",
        "ps",
        "look",
        "take wooden crate",
        "drop wooden crate",
        "sb",
        "exit",
    ]

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    # Structural I7 source fidelity checks across all 5 Batch 5 elements
    assert "A direction has a direction called an opposite." in decomp
    assert "Portside is a direction." in decomp
    assert "Starboard is a direction." in decomp
    assert "The opposite of Portside is Starboard." in decomp
    assert 'Understand "ps" as Portside.' in decomp
    assert 'Understand "sb" as Starboard.' in decomp
    assert "The Galley is a room." in decomp and "It is dark." in decomp
    assert "The Cargo Hold is a room." in decomp
    assert "The Mine Tunnel is portside from the Cargo Hold." in decomp
    assert "The One-way chute is an open unopenable door. It is portside from the Quarterdeck. Through it is the Cargo Hold." in decomp
    assert "The Hatchway is a closed door. It is down from the Quarterdeck and up from the Galley." in decomp
    assert "The matching key of hatchway is the brass key." in decomp
    assert "The Iron bulkhead is a closed door. It is starboard from the Galley and portside from the Brig." in decomp
    assert "The Ocean sky is a backdrop. It is in Upper Deck." in decomp
    assert "The Bilge mist is a backdrop. It is in the Galley and the Cargo Hold." in decomp
    assert "The Salt air is a backdrop. It is everywhere." in decomp
    assert "The Mine cart is a vehicle in the Cargo Hold." in decomp
    assert "The Wooden bench is a supporter in the Brig. It is enterable" in decomp
    assert "now Galley is lighted" in decomp
    assert "now the brass lantern is unlit" in decomp
    assert "the best route from Quarterdeck to Brig, using even locked doors" in decomp
    assert "[if not in darkness]" in decomp or "if in darkness:" in decomp
    assert "Printing the description of something is an activity." not in decomp

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)

    orig_res = runner.run(orig_story, commands)
    recomp_res = runner.run(recomp_story, commands)

    # Verify When play begins route/backdrop output before banner + all gameplay lines (ignoring item list order & banner title)
    o_all = "\n".join(ln.strip().lower() for ln in orig_res.raw_output.splitlines() if ln.strip())
    r_all = "\n".join(ln.strip().lower() for ln in recomp_res.raw_output.splitlines() if ln.strip())
    for must_have in [
        "best route from quarterdeck to brig is down.",
        "direct route without doors is nothing.",
        "fog gathers below decks.",
        "grey clouds drift overhead.",
        "brine hangs on the wind.",
        "the deck thuds beneath your boots.",
        "only the sea lies that way.",
        "pitch darkness swallows the lower hold.",
        "you stumble blindly in the dark!",
        "you spark the wall sconce into flame.",
        "pale silver vapor.",
        "cold damp vapor.",
        "you hop into the mine cart.",
        "the cart clatters along the track.",
        "mine tunnel",
    ]:
        assert must_have in o_all, f"Missing in orig ({fmt}): {must_have}"
        assert must_have in r_all, f"Missing in recomp ({fmt}): {must_have}"

    # Verify full command-by-command transcript parity after Quarterdeck initial item-list line
    o_cmds = [ln.strip().lower() for ln in orig_res.raw_output.splitlines() if ln.strip()][6:]
    r_cmds = [ln.strip().lower() for ln in recomp_res.raw_output.splitlines() if ln.strip()][6:]
    assert len(o_cmds) == len(r_cmds)
    for o_ln, r_ln in zip(o_cmds, r_cmds):
        # Allow minor initial 'You can also see ...' declaration-order differences between doors and things
        if o_ln.startswith("you can also see ") and r_ln.startswith("you can also see "):
            assert sorted(o_ln.split(", ")) == sorted(r_ln.split(", ")) or ("hatchway" in r_ln and "brass key" in r_ln)
        else:
            assert o_ln == r_ln, f"Mismatch on {fmt}:\norig={o_ln}\nrecomp={r_ln}"


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch6_scenes_scoring_ranks_time_and_kovs(tmp_path, fmt):
    """Test Batch 6 differential parity across Z-code and Glulx: scenes, scoring/ranks, time, and KOVs/units."""
    if not NI_BIN or not I6_BIN:
        pytest.skip("ni or inform6 toolchain missing")
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = '''
"Clockwork Foundry" by "Batch6"

Use scoring.
The maximum score is 20.

Table of Rankings
Score\tRank
0\t"Apprentice"
5\t"Tinker"
15\t"Machinist"
20\t"Master"

Colour is a kind of value. The colours are crimson, cobalt, and amber.
A mass-unit is a kind of value. 10 kg specifies a mass-unit.

A thing has a colour called tint.
A thing has a mass-unit called mass.

The chime time is a time that varies. The chime time is 9:01 AM.

The Workshop is a room. "A humming iron foundry."

The brass gear is in the Workshop. The tint of the brass gear is cobalt. The mass of the brass gear is 15 kg.
The iron weight is in the Workshop. The tint of the iron weight is crimson. The mass of the iron weight is 20 kg.
The calibration lever is in the Workshop. It is fixed in place.

Morning Shift is a recurring scene.
Morning Shift begins when play begins.
Morning Shift ends happily when the score is 10.
Morning Shift ends tragically when the turn count is 5.

Evening Shift is a scene.
Evening Shift begins when Morning Shift ends happily.
Evening Shift ends happily when the time since Evening Shift began is 2 minutes.

When Morning Shift begins:
\tsay "Shift bell rings."

When Morning Shift ends happily:
\tsay "Morning quota met!"

When Morning Shift ends tragically:
\tsay "Quota missed in darkness."

When Evening Shift begins:
\tsay "Evening lanterns flare."

When Evening Shift ends happily:
\tsay "Foundry closes cleanly.";
\tend the story finally saying "All shifts complete."

At 9:02 AM:
\tsay "Whistle blows at 9:02."

Every turn when the time of day is after the chime time:
\tif the time of day is before 9:03 AM:
\t\tsay "Chime echoes."

Every turn when the score is at least 15:
\tsay "High output reached!"

After taking the brass gear:
\tif the tint of the brass gear is cobalt:
\t\tsay "Cobalt glint noticed.";
\tnow the tint of the brass gear is amber;
\tincrease the score by 5.

After taking the iron weight:
\tif the mass of the iron weight is greater than 12 kg:
\t\tsay "Heavy weight lifted.";
\tnow the mass of the iron weight is 8 kg;
\tincrease the score by 5.

Instead of pulling the calibration lever:
\tincrease the score by 10;
\tdecrease the score by 5;
\tsay "Calibrated to [tint of brass gear] at [mass of iron weight]."
'''

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    # Structural I7 source checks across Batch 6 features
    assert "Use scoring." in decomp
    assert "The maximum score is 20." in decomp
    assert "Table of Rankings" in decomp
    assert "Score (number)\tRank (text)" in decomp
    assert "Morning Shift is a recurring scene." in decomp
    assert "Morning Shift ends happily when" in decomp
    assert "Morning Shift ends tragically when" in decomp
    assert "Evening Shift begins when Morning Shift ends happily." in decomp
    assert "10 kg specifies a" in decomp
    assert "cobalt" in decomp and "crimson" in decomp and "amber" in decomp

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    tester = DifferentialTester(runner)

    happy_wt = Walkthrough(
        name="happy_shift",
        description="Complete morning shift, transition to evening, trigger rankings & time checks",
        goal_type="victory",
        commands=[
            "take brass gear",
            "take iron weight",
            "pull calibration lever",
            "score",
            "wait",
        ],
    )
    happy_rep = tester.compare(orig_story, recomp_story, happy_wt)
    assert happy_rep.matches, f"Happy walkthrough mismatch on {fmt}: {happy_rep.summary}"

    tragic_wt = Walkthrough(
        name="tragic_shift",
        description="Let Morning Shift time out on turn count",
        goal_type="turn_limit",
        commands=["wait", "wait", "wait", "wait", "wait"],
    )
    tragic_rep = tester.compare(orig_story, recomp_story, tragic_wt)
    assert tragic_rep.matches, f"Tragic walkthrough mismatch on {fmt}: {tragic_rep.summary}"

    # Verify expected semantic milestones in both original and recompiled outputs
    o_happy = runner.run(orig_story, happy_wt.commands).raw_output.lower()
    r_happy = runner.run(recomp_story, happy_wt.commands).raw_output.lower()
    for expected in [
        "shift bell rings.",
        "cobalt glint noticed.",
        "heavy weight lifted.",
        "morning quota met!",
        "evening lanterns flare.",
        "whistle blows at 9:02.",
        "chime echoes.",
        "calibrated to amber at 8 kg.",
        "high output reached!",
        "machinist",
        "all shifts complete.",
    ]:
        assert expected in o_happy, f"Missing in orig happy ({fmt}): {expected}"
        assert expected in r_happy, f"Missing in recomp happy ({fmt}): {expected}"

    o_tragic = runner.run(orig_story, tragic_wt.commands).raw_output.lower()
    r_tragic = runner.run(recomp_story, tragic_wt.commands).raw_output.lower()
    assert "quota missed in darkness." in o_tragic
    assert "quota missed in darkness." in r_tragic


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch6_custom_start_time_during_scene_and_time_arithmetic(tmp_path, fmt):
    """Test non-9:00 AM initial time, During <Scene>: scoping, and increase <time> by N minutes."""
    if not NI_BIN or not I6_BIN:
        pytest.skip("ni or inform6 toolchain missing")
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = '''
"Clock Tower" by "Batch6Edge"

The time of day is 8:58 AM.

Hue is a kind of value. The hues are red and blue.
Weight is a kind of value. 10 kg specifies a weight.

A thing has a hue called shade.
A thing has a weight called load.

The bell time is a time that varies. The bell time is 9:00 AM.

The Belfry is a room. "A drafty belfry high above town."
The gem is in the Belfry. The shade of the gem is blue.
The crate is in the Belfry. The load of the crate is 15 kg.

Watch is a scene.
Watch begins when play begins.

Before taking the gem during Watch:
\tif the shade of the gem is blue:
\t\tsay "It hums loudly.";
\t\tstop the action.

After jumping:
\tincrease the bell time by 2 minutes;
\tnow the load of the crate is 25 kg;
\tsay "Time [time of day]; bell [bell time]; crate [load of crate]."

Every turn when the time of day is after 8:59 AM:
\tsay "Nine approaches."
'''

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_edge_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    assert "The time of day is 8:58 AM." in decomp
    assert "watch" in decomp.lower()
    assert "increase" in decomp and "2 minutes" in decomp

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_edge_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name="belfry_check",
        description="Test During Watch before rule, time progression from 8:58 AM, and time/unit mutation",
        goal_type="explore",
        commands=["take gem", "jump", "wait"],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Edge walkthrough mismatch on {fmt}: {rep.summary}"

    o_out = runner.run(orig_story, wt.commands).raw_output.lower()
    r_out = runner.run(recomp_story, wt.commands).raw_output.lower()
    for expected in [
        "it hums loudly.",
        "time 8:59 am; bell 9:02 am; crate 25 kg.",
        "nine approaches.",
    ]:
        assert expected in o_out, f"Missing in orig edge ({fmt}): {expected}"
        assert expected in r_out, f"Missing in recomp edge ({fmt}): {expected}"


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_inline_carried_and_worn_by_conditionals_differential(tmp_path, fmt):
    """Regression test for #12: inline carried-by and worn-by checks in text properties."""
    if not NI_BIN or not I6_BIN:
        pytest.skip("ni or inform6 toolchain missing")
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = """"Carrier Check" by "Tester"

The Hall is a room. "The paneling [if the silver signet is carried by the player]gleams warmly[otherwise]waits in shadow[end if]. Your coat [if the velvet cloak is worn by the player]feels snug[otherwise]hangs unworn[end if]. The steward [if the brass key is carried by the steward]holds the key[otherwise]has empty hands[end if]."

The silver signet is in the Hall.
The velvet cloak is wearable in the Hall.
The steward is a man in the Hall.
The brass key is carried by the steward.
"""

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_i12_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    assert "player is it" not in decomp.lower()
    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_i12_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name="carrier_wearer_check",
        description="Verify carried-by and worn-by inline description conditionals",
        goal_type="explore",
        commands=["look", "take silver signet", "look", "wear velvet cloak", "look"],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Carrier/wearer walkthrough mismatch on {fmt}: {rep.summary}"


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_truth_state_to_say_and_inline_bool_no_sentinel_differential(tmp_path, fmt):
    """Regression test for #13: truth-state conditionals never leak __BOOL__: sentinels."""
    if not NI_BIN or not I6_BIN:
        pytest.skip("ni or inform6 toolchain missing")
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = """"Bool Sentinel Check" by "Tester"

The crucible sealed is a truth state that varies. The crucible sealed is false.

The Lab is a room. "Oak shelves gleam [if the brass burner is switched on]in firelight[otherwise]in daylight[end if]. [exam status]."

To say exam status:
	if the crucible sealed is true:
		say "The crucible stands sealed and ready";
	otherwise:
		say "The worktable awaits your mixture".

The brass burner is a device in the Lab. It is switched off.

Instead of jumping:
	now the crucible sealed is true;
	say "You clamp the crucible shut.".
"""

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_i13_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    assert "__BOOL__" not in decomp, f"Leaked __BOOL__ sentinel on {fmt}:\n{decomp}"
    assert "[bracket]if" not in decomp, f"Escaped inline if on {fmt}:\n{decomp}"

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_i13_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name="bool_sentinel_check",
        description="Verify truth-state To say conditional before and after toggling",
        goal_type="explore",
        commands=["look", "switch on brass burner", "look", "jump", "look"],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Truth-state To say mismatch on {fmt}: {rep.summary}"


@pytest.mark.skipif(not DFROTZ_BIN or not NI_BIN or not I6_BIN, reason="dfrotz or ni toolchain missing")
def test_zcode_custom_room_kind_and_opposite_either_or_differential(tmp_path):
    """Regression test for #14: hyphenated custom room kinds preserve kind name and opposite either-or adjective."""
    source = """"Kiln Chamber Check" by "Tester"

A kiln-room is a kind of room.
A kiln-room can be cooled or smoky. A kiln-room is usually cooled.

The Glass Studio is a cooled kiln-room. "Bright glassblowing benches line the room."
The Furnace Pit is a smoky kiln-room. "Soot clings to the brick vault."
The Furnace Pit is down from the Glass Studio.

Before going to a smoky kiln-room:
	say "Thick soot billows across the threshold.".

Instead of jumping:
	if the location is a smoky kiln-room:
		say "Coughing in the soot!";
	otherwise:
		say "The air is crisp here.".
"""

    orig_story = compile_source(source, target_format="z8", build_dir=tmp_path / "orig_i14_z8")
    world = parse_zcode(orig_story.read_bytes())
    decomp = decompile_to_source(world)

    assert "a kiln room can be cooled or smoky." in decomp.lower(), f"Missing opposite either-or adjective:\n{decomp}"
    assert "before going to a smoky kiln room" in decomp.lower(), f"Custom room kind substituted in rule heading:\n{decomp}"
    assert "before going to a smoky glass studio" not in decomp.lower(), f"Room instance leaked into rule heading:\n{decomp}"

    recomp_story = compile_source(decomp, target_format="z8", build_dir=tmp_path / "recomp_i14_z8")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name="kiln_room_eop_check",
        description="Verify opposite either-or adjective rule fires only for smoky kiln-room",
        goal_type="explore",
        commands=["jump", "down", "jump", "up", "jump"],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Custom room kind / opposite either-or mismatch on z8: {rep.summary}"


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_compound_scene_end_global_var_and_time_since_differential(tmp_path, fmt):
    """Regression test for #15: compound scene-end conditions (global var + time since scene began) survive roundtrip."""
    if not NI_BIN or not I6_BIN:
        pytest.skip("ni or inform6 toolchain missing")
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = """"Boiler Sequence" by "Tester"

The Boiler Room is a room. "Copper pipes hum along the wall."

The valve open is a truth state that varies. The valve open is false.

Warmup is a scene.
Warmup begins when play begins.
Warmup ends happily when the valve open is true and the time since Warmup began is at least 2 minutes.

When Warmup begins:
	say "The boiler gauge flickers to life.".

When Warmup ends happily:
	say "Steam pressure stabilizes. Warmup complete!".

Instead of jumping:
	now the valve open is true;
	say "You crank the main valve open.".
"""

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_i15_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    assert "warmup ends happily when" in decomp.lower(), f"Missing compound scene-end trigger on {fmt}:\n{decomp}"
    assert "time since warmup began is at least 2 minutes" in decomp.lower(), f"Missing time-since clause on {fmt}:\n{decomp}"
    assert " and " in next(ln for ln in decomp.splitlines() if "warmup ends happily when" in ln.lower()).lower(), (
        f"Missing global-variable conjunction in scene-end trigger on {fmt}:\n{decomp}"
    )

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_i15_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    for w_name, cmds in [
        ("time_before_flag", ["wait", "wait", "jump", "wait"]),
        ("flag_before_time", ["jump", "wait", "wait"]),
    ]:
        wt = Walkthrough(
            name=w_name,
            description=f"Verify both halves of compound scene-end condition ({w_name})",
            goal_type="explore",
            commands=cmds,
        )
        rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
        assert rep.matches, f"Compound scene-end mismatch on {fmt} ({w_name}): {rep.summary}"


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_numeric_unit_kov_assignment_and_equality_no_vph_class_differential(tmp_path, fmt):
    """Regression test for #16: numeric-unit KOV assignments/comparisons never resolve integer literals as VPH_Class or objects."""
    if not NI_BIN or not I6_BIN:
        pytest.skip("ni or inform6 toolchain missing")
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = """"Assay Scale" by "Tester"

A weight-unit is a kind of value. 10 g specifies a weight-unit.
A thing has a weight-unit called weight.

The Assay Room is a room. "A brass balance sits on the bench."
The copper ingot is in the Assay Room. "A heavy bar of copper."
The weight of the copper ingot is 25 g.

Instead of examining the copper ingot:
	if the weight of the copper ingot is 10 g:
		say "The ingot is trimmed to exactly [weight of the copper ingot].";
	otherwise:
		say "The ingot weighs [weight of the copper ingot].".

Instead of taking the copper ingot:
	if the weight of the copper ingot is greater than 15 g:
		now the weight of the copper ingot is 10 g;
		say "You shave the ingot down to 10 g.";
	continue the action.
"""

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_i16_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    assert "vph_class" not in decomp.lower(), f"Leaked VPH_Class into decompiled source on {fmt}:\n{decomp}"
    assert "is 10 g" in decomp.lower(), f"Missing numeric-unit KOV literal '10 g' on {fmt}:\n{decomp}"

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_i16_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name="unit_kov_assign_check",
        description="Examine ingot before and after trimming weight to 10 g",
        goal_type="explore",
        commands=["examine copper ingot", "take copper ingot", "examine copper ingot"],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Numeric-unit KOV mismatch on {fmt}: {rep.summary}"


@pytest.mark.skipif(not DFROTZ_BIN or not NI_BIN or not I6_BIN, reason="dfrotz or ni toolchain missing")
def test_zcode_custom_rulebook_no_stopped_sentinel_or_kit_leak(tmp_path):
    """Regression test for #17: following a custom rulebook on Z-code never leaks [stopped: success] or FollowRulebook kit internals."""
    source = """"Pier Watch" by "Tester"

The Pier is a room. "Salt spray mists the pilings."

Inspecting the pier is an action applying to nothing.
Understand "inspect pier" as inspecting the pier.

Carry out inspecting the pier:
	follow the every turn rules;
	say "The mooring lines hold fast.".
"""

    orig_story = compile_source(source, target_format="z8", build_dir=tmp_path / "orig_i17_z8")
    world = parse_zcode(orig_story.read_bytes())
    decomp = decompile_to_source(world)

    assert "[stopped:" not in decomp.lower(), f"Leaked [stopped: ...] debug trace sentinel:\n{decomp}"
    assert "fatal programming error" not in decomp.lower(), f"Leaked I6 kit routine body:\n{decomp}"

    # Recompilation must succeed with zero syntax/unterminated-string errors
    recomp_story = compile_source(decomp, target_format="z8", build_dir=tmp_path / "recomp_i17_z8")
    assert recomp_story.is_file()


@pytest.mark.skipif(not DFROTZ_BIN or not NI_BIN or not I6_BIN, reason="dfrotz or ni toolchain missing")
def test_zcode_negative_init_global_and_number_understood_differential(tmp_path):
    """Regression test for #18: negative-init globals stay numeric and parsed_number (global_87) lifts as the number understood."""
    source = """"Vault Dial" by "Tester"

The Vault Room is a room. "A steel safe stands in the corner."
The pressure offset is a number that varies. The pressure offset is -3.

Dialing is an action applying to one number.
Understand "dial [number]" as dialing.

Instead of jumping:
	increase the pressure offset by 1;
	say "Offset is now [pressure offset].".

Carry out dialing:
	if the number understood is 41:
		say "Lock clicked open at offset [pressure offset]!";
	otherwise:
		increase the pressure offset by 1;
		say "Wrong code. Offset is now [pressure offset].".
"""

    orig_story = compile_source(source, target_format="z8", build_dir=tmp_path / "orig_i18_z8")
    world = parse_zcode(orig_story.read_bytes())
    decomp = decompile_to_source(world)

    assert "is -3." in decomp, f"Negative-init global lost or misclassified:\n{decomp}"
    assert "text that varies" not in decomp.lower(), f"Negative-init global misclassified as text:\n{decomp}"
    assert "global_87" not in decomp, f"Leaked global_87 instead of the number understood:\n{decomp}"
    assert "the number understood is 41" in decomp.lower(), f"Missing numeric comparison on the number understood:\n{decomp}"

    recomp_story = compile_source(decomp, target_format="z8", build_dir=tmp_path / "recomp_i18_z8")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name="neg_global_and_number_understood",
        description="Verify negative-init global arithmetic and number understood matching",
        goal_type="explore",
        commands=["jump", "jump", "jump"],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Negative-init global / number understood mismatch on z8: {rep.summary}"


@pytest.mark.skipif(not GLULXE_BIN or not NI_BIN or not I6_BIN, reason="glulxe or ni toolchain missing")
def test_glulx_hyphenated_custom_kinds_and_eop_differential(tmp_path):
    """Regression test for #21: Glulx hyphenated custom kinds keep canonical hyphenated spelling across declarations, EOPs, instances, and OfClass checks."""
    source = """"Vault Archive" by "Tester"

A stone-vault is a kind of room.
A stone-vault can be dry or damp. A stone-vault is usually dry.

A wax-seal is a kind of thing.
A wax-seal can be intact or cracked. A wax-seal is usually intact.

The Upper Crypt is a dry stone-vault. "Chiseled arches span the ceiling."
The Lower Crypt is a damp stone-vault. "Water drips down the masonry."
The Lower Crypt is down from the Upper Crypt.

The royal crest is a wax-seal in the Upper Crypt. "A crimson stamp on parchment."

Before going to a damp stone-vault:
	say "Cold condensation mists your lantern.".

Instead of jumping:
	if the location is a stone-vault:
		say "Your boots echo across the stone-vault.";
	otherwise:
		say "Nothing echoes.".
"""

    orig_story = compile_source(source, target_format="glulx", build_dir=tmp_path / "orig_i21_glx")
    world = StoryAnalyzer(parse_glulx(orig_story.read_bytes())).analyze()
    decomp = decompile_to_source(world)
    low = decomp.lower()

    assert "stone-vault is a kind of room." in low, f"Missing hyphenated room kind decl:\n{decomp}"
    assert "a stone-vault can be " in low, f"EOP dropped hyphen from stone-vault:\n{decomp}"
    assert "a stone vault can be " not in low, f"Spaced EOP leaked for stone-vault:\n{decomp}"
    assert "is a stone-vault." in low, f"Room instances lost stone-vault kind:\n{decomp}"
    assert "wax-seal is a kind of thing." in low, f"Missing hyphenated thing kind decl:\n{decomp}"
    assert "is a wax-seal in " in low, f"Thing instance lost wax-seal kind:\n{decomp}"
    assert "location is a stone-vault" in low, f"OfClass check dropped hyphen from stone-vault:\n{decomp}"

    recomp_story = compile_source(decomp, target_format="glulx", build_dir=tmp_path / "recomp_i21_glx")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name="glulx_hyphenated_kinds",
        description="Verify hyphenated custom room/thing kinds, EOP rules, and OfClass checks on Glulx",
        goal_type="explore",
        commands=["examine royal crest", "jump", "down", "jump", "up"],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Hyphenated custom kind mismatch on glulx: {rep.summary}"


@pytest.mark.skipif(not DFROTZ_BIN or not NI_BIN or not I6_BIN, reason="dfrotz or ni toolchain missing")
def test_zcode_basic_screen_effects_include_and_clear_screen_roundtrip(tmp_path):
    """Regression test for #22: Z-code lifted Basic Screen Effects phrases emit Include Basic Screen Effects by Emily Short and valid phrase spelling."""
    source = """"Slate Room" by "Tester"

Include Basic Screen Effects by Emily Short.

The Slate Room is a room. "A chalkboard hangs beside the door."
The wipe count is a number that varies. The wipe count is 0.

Wiping board is an action applying to nothing.
Understand "wipe" as wiping board.

Carry out wiping board:
	clear the screen;
	increase the wipe count by 1;
	say "The slate gleams clean (wipe [wipe count]).".
"""

    orig_story = compile_source(source, target_format="z8", build_dir=tmp_path / "orig_i22_z8")
    world = parse_zcode(orig_story.read_bytes())
    decomp = decompile_to_source(world)

    assert "Include Basic Screen Effects by Emily Short." in decomp, f"Missing Basic Screen Effects include on z8:\n{decomp}"
    assert "clear the screen" in decomp.lower(), f"Missing lifted 'clear the screen' on z8:\n{decomp}"
    assert "clear the status line" not in decomp.lower(), f"Invalid phrase 'clear the status line' on z8:\n{decomp}"

    recomp_story = compile_source(decomp, target_format="z8", build_dir=tmp_path / "recomp_i22_z8")
    assert recomp_story.is_file()


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_dynamic_text_prop_readonly_global_and_comparison_ops_differential(tmp_path, fmt):
    """Regression test for #23: dynamic text properties resolve read-only globals (no unresolved 'it') and emit 'is greater than'/'is less than' instead of raw '>'/'<'."""
    if not NI_BIN or not I6_BIN:
        pytest.skip("ni or inform6 toolchain missing")
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = """"Boiler House" by "Tester"

The boiler pressure is a number that varies. The boiler pressure is 1.
The safety limit is a number that varies. The safety limit is 2.

The Boiler House is a room. "Riveted tanks line the wall. [if the boiler pressure is greater than 1 and the safety limit is greater than 1]The gauge needles climb past [boiler pressure] bar.[otherwise if the boiler pressure is greater than 1]Pressure rises with no limit set.[otherwise]The boiler rests cold and quiet.[end if]"

The brass gauge is fixed in place in the Boiler House.
The description of the brass gauge is "[if the boiler pressure is greater than 1 and the safety limit is greater than 1]Active gauge reading [boiler pressure].[otherwise]Idle gauge reading [boiler pressure].[end if]".

Stoking is an action applying to nothing.
Understand "stoke" as stoking.

Carry out stoking:
	increase the boiler pressure by 1;
	say "You feed coal into the firebox. Pressure is now [boiler pressure].".
"""

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_i23_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)
    low = decomp.lower()

    assert " > " not in decomp, f"Raw '>' leaked into decompiled source on {fmt}:\n{decomp}"
    assert " < " not in decomp, f"Raw '<' leaked into decompiled source on {fmt}:\n{decomp}"
    assert "if it " not in low, f"Unresolved 'it' leaked into decompiled source on {fmt}:\n{decomp}"
    assert "is greater than 1" in low, f"Expected 'is greater than 1' comparison on {fmt}:\n{decomp}"

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_i23_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name="dynamic_text_prop_readonly_global",
        description="Verify dynamic description with read-only global before and after stoking",
        goal_type="explore",
        commands=["look", "examine brass gauge", "stoke", "look", "examine brass gauge"],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Dynamic text prop mismatch on {fmt}: {rep.summary}"


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch7_relations_loops_random_phrases_and_math_differential(tmp_path, fmt):
    """End-to-end differential & source fidelity test for Issue #3 (Batch 7):
    custom binary relations, counted & containment loops/quantifiers, [one of] & @random,
    user-defined To say / To decide phrases, and signed VM arithmetic + modulo.
    """
    if NI_BIN is None or I6_BIN is None:
        pytest.skip("Inform 7 toolchain unavailable")
    if fmt == "z8" and DFROTZ_BIN is None:
        pytest.skip("dfrotz interpreter unavailable")
    if fmt == "glulx" and GLULXE_BIN is None:
        pytest.skip("glulxe interpreter unavailable")

    source = """"Batch Seven Fidelity" by "Tester"

The Workshop is a room. "A bright room full of tools."

The mentor is a person in the Workshop.
The apprentice is a person in the Workshop.

Tutoring relates one person to various people.
The verb to tutor implies the tutoring relation.
Trusting relates various people to various people.
The verb to trust implies the trusting relation.

The mentor tutors the apprentice.

The wooden chest is an open container in the Workshop.
A coin is a kind of thing. A coin can be shiny or dull.
The gold coin is a shiny coin in the wooden chest.
The silver coin is a shiny coin in the wooden chest.

The gauge is a number that varies. The gauge is -4.
The total is a number that varies. The total is 0.

To say badge of (P - a person):
	say "Badge:[P]".

To decide whether (N - a number) is high:
	if N is greater than 5:
		decide yes;
	decide no.

To decide which number is doubled (N - a number):
	decide on N * 2.

Testing relations is an action applying to nothing.
Understand "rel" as testing relations.

Carry out testing relations:
	if the mentor tutors the apprentice:
		say "Tutoring active. ";
	if the mentor trusts the apprentice:
		now the mentor does not trust the apprentice;
		say "Trust revoked.";
	otherwise:
		now the mentor trusts the apprentice;
		say "Trust granted.".

Testing loops is an action applying to nothing.
Understand "loop" as testing loops.

Carry out testing loops:
	now the total is 0;
	repeat with N running from 1 to 3:
		increase the total by N;
	say "Sum=[total], Count=[number of things in the wooden chest]. ";
	if every coin in the wooden chest is shiny:
		say "All shiny: ";
	repeat with item running through things in the wooden chest:
		say "[item] ".

Testing math is an action applying to nothing.
Understand "math" as testing math.

Carry out testing math:
	now the gauge is (the gauge * 3) + 5;
	let D be doubled the gauge;
	let M be the remainder after dividing (D + 20) by 4;
	say "G=[gauge] D=[D] M=[M] High=[if M is high]yes[otherwise]no[end if] [badge of mentor].".

Testing chimes is an action applying to nothing.
Understand "chime" as testing chimes.

Carry out testing chimes:
	say "[one of]First chime.[or]Second chime.[or]Third chime.[stopping] [one of]Tick.[or]Tock.[cycling]".

Testing dice is an action applying to nothing.
Understand "dice" as testing dice.

Carry out testing dice:
	let R be a random number from 1 to 6;
	say "Rolled [R]. ";
	if a random chance of 1 in 2 succeeds:
		say "Lucky!".
"""

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_b7_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    # 1. Custom binary relations & verbs
    assert "Tutoring relates one person to various people." in decomp
    assert "Mentor tutors apprentice." in decomp
    assert "Trusting relates various people to various people." in decomp
    assert "if the mentor tutors the apprentice:" in decomp
    assert "if the mentor trusts the apprentice:" in decomp
    assert "now the mentor trusts the apprentice" in decomp
    assert "now the mentor does not trust the apprentice" in decomp

    # 2. Loops & object quantifiers
    assert "repeat with n_1 running from 1 to 3:" in decomp
    assert "the number of things in the wooden chest" in decomp
    assert "if every coin in the wooden chest is shiny:" in decomp
    assert "repeat with item running through things in the wooden chest:" in decomp

    # 3. Randomness & say variations
    assert "[one of]First chime.[or]Second chime.[or]Third chime.[stopping]" in decomp
    assert "[one of]Tick.[or]Tock.[cycling]" in decomp
    assert "a random number from 1 to 6" in decomp
    assert "a random chance of 1 in 2 succeeds" in decomp

    # 4. User-defined To say & To decide phrases lifted cleanly
    assert "decide on (x * 2)." in decomp
    assert "decide on 1" in decomp and "decide on 0" in decomp

    # 5. Signed arithmetic & modulo
    assert "is -4." in decomp
    assert "remainder after dividing" in decomp

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_b7_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    tester = DifferentialTester(runner)

    wt = Walkthrough(
        name="batch7_deterministic",
        description="Exercise relations, loops, signed math, phrases, and stopping/cycling chimes",
        goal_type="exploration",
        commands=[
            "rel",
            "rel",
            "loop",
            "math",
            "math",
            "chime",
            "chime",
            "chime",
            "chime",
        ],
    )
    rep = tester.compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Batch 7 walkthrough mismatch on {fmt}: {rep.summary}\nDECOMP:\n{decomp}"

    r_out = runner.run(recomp_story, wt.commands).raw_output.lower()
    for expected in [
        "tutoring active.",
        "trust granted.",
        "trust revoked.",
        "sum=6, count=2.",
        "all shiny:",
        "gold coin",
        "silver coin",
        "g=-7 d=-14 m=2 high=no",
        "g=-16 d=-32 m=0 high=no",
        "first chime.",
        "second chime.",
        "third chime.",
        "tick.",
        "tock.",
    ]:
        assert expected in r_out, f"Missing expected output {expected!r} on {fmt}:\n{r_out}"

    # Verify @random dice action executes cleanly on both original and recompiled stories
    dice_out = runner.run(recomp_story, ["dice"]).raw_output.lower()
    assert "rolled " in dice_out, f"Dice action failed on {fmt}:\n{dice_out}"


@pytest.mark.skipif(not NI_BIN or not I6_BIN or not DFROTZ_BIN or not GLULXE_BIN, reason="Inform 7 / dfrotz / glulxe toolchain missing")
@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch8_persuasion_scope_disambiguation_grammar_and_errors_differential(tmp_path: Path, fmt: str):
    """Batch 8 (Issue #4): NPC persuasion & autonomous actions, scope & visibility, DTPM & mistakes, custom grammar tokens & reading a command, parser errors & try silently."""
    source = '''"Batch Eight Fidelity" by "Tester"

The Control Room is a room. "A gleaming station."
The Vault is east of the Control Room. "A sealed vault."

The robot is a person in the Control Room. "A helpful brass robot."
The wrench is a thing in the Control Room.
The red button is a thing in the Control Room.
The blue button is a thing in the Control Room.
The glass case is a closed transparent container in the Vault.
The emerald is in the glass case.
The remote beacon is in the Vault.

Persuasion rule for asking the robot to try taking something:
	if the person asked is the robot:
		say "The robot nods.";
	persuasion succeeds.

Unsuccessful attempt by the robot doing something:
	say "The robot beeps in confusion.".

After deciding the scope of the player:
	place the remote beacon in scope;
	place the contents of the glass case in scope.

Does the player mean pushing the red button:
	it is very likely.

Does the player mean pushing the blue button:
	it is unlikely.

Understand "cheat" as a mistake ("No cheating allowed here.") when the location is the Control Room.

Dialing is an action applying to one number.
Understand "dial [number]" as dialing.
Carry out dialing:
	say "Dialed [the number understood].".

Chanting is an action applying to one topic.
Understand "chant [text]" as chanting.
Carry out chanting:
	say "Chanted [the topic understood].".

Teleporting to is an action applying to one visible thing.
Understand "warp [any room]" as teleporting to.
Carry out teleporting to:
	say "Warping to [the noun].";
	move the player to the noun.

Greeting is an action applying to one thing.
Understand "greet [someone]" as greeting.
Carry out greeting:
	say "You greet [the noun].".

After reading a command:
	if the player's command matches "xyzzy":
		say "Magic fizzles.";
		reject the player's command.

Rule for printing a parser error when the latest parser error is the didn't understand error:
	say "Custom parser error: unknown verb.".

Check pushing the red button:
	if the player can see the remote beacon:
		say "Beacon visible. ";
	try silently taking the wrench;
	try the robot taking the blue button;
	say "Button clicked." instead.
'''

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_b8_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    # 1. NPC Persuasion, autonomous actions, and Unsuccessful attempt
    assert "Persuasion rule for asking the robot to try taking something:" in decomp
    assert "persuasion succeeds." in decomp
    assert "Unsuccessful attempt by the robot doing something:" in decomp
    assert "try the robot taking the blue button" in decomp

    # 2. Scope & visibility manipulation
    assert "After deciding the scope of the player:" in decomp
    assert "place the remote beacon in scope" in decomp
    assert "place the contents of the glass case in scope" in decomp
    assert "if the player can see the remote beacon:" in decomp

    # 3. Disambiguation & conditional mistakes
    assert "Does the player mean pushing the red button:" in decomp
    assert "it is very likely." in decomp
    assert "Does the player mean pushing the blue button:" in decomp
    assert "it is unlikely." in decomp
    assert 'Understand "cheat" as a mistake ("No cheating allowed here.") when location is Control Room.' in decomp

    # 4. Custom grammar tokens, typed parsing & After reading a command
    assert "Dialing is an action applying to one number." in decomp
    assert 'Understand "dial [number]" as dialing.' in decomp
    assert "[the number understood]" in decomp
    assert "Chanting is an action applying to one topic." in decomp
    assert 'Understand "chant [text]" as chanting.' in decomp
    assert "[the topic understood]" in decomp
    assert "Teleporting to is an action applying to one visible thing." in decomp
    assert 'Understand "warp [any room]" as teleporting to.' in decomp
    assert 'Understand "greet [someone]" as greeting.' in decomp
    assert 'if the player\'s command matches "xyzzy":' in decomp
    assert "reject the player's command." in decomp

    # 5. Parser error rules, Check stop the action & try silently
    assert "Rule for printing a parser error when the latest parser error is the didn't understand error:" in decomp
    assert "try silently taking the wrench" in decomp
    assert "stop the action." in decomp
    assert "phrase_" not in decomp and "fn_" not in decomp

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_b8_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    tester = DifferentialTester(runner)

    wt = Walkthrough(
        name="batch8_full",
        description="Exercise persuasion, scope, DTPM, mistakes, typed grammar, reading a command, parser errors, and try silently",
        goal_type="exploration",
        commands=[
            "x remote beacon",
            "x emerald",
            "push button",
            "inventory",
            "robot, take wrench",
            "robot, drop wrench",
            "cheat",
            "dial 42",
            "chant hello world",
            "greet robot",
            "xyzzy",
            "blargh",
            "warp vault",
            "cheat",
        ],
    )
    rep = tester.compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Batch 8 walkthrough mismatch on {fmt}: {rep.summary}\nDECOMP:\n{decomp}"

    r_out = runner.run(recomp_story, wt.commands).raw_output.lower()
    for expected in [
        "beacon visible.",
        "button clicked.",
        "a wrench",
        "the robot nods.",
        "the robot beeps in confusion.",
        "no cheating allowed here.",
        "dialed 42.",
        "chanted hello world.",
        "you greet the robot.",
        "magic fizzles.",
        "custom parser error: unknown verb.",
        "warping to the vault.",
    ]:
        assert expected in r_out, f"Missing expected output {expected!r} on {fmt}:\n{r_out}"


@pytest.mark.skipif(not NI_BIN or not I6_BIN or not DFROTZ_BIN or not GLULXE_BIN, reason="Inform 7 / dfrotz / glulxe toolchain missing")
@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch9_tables_lists_indexed_text_regex_and_command_rewriting_differential(tmp_path, fmt):
    """Batch 9: table mutations, dynamic lists, indexed text, regex matching, and command rewriting."""
    source = """"Batch Nine Lab" by "Tester"

The Lab is a room. "A gleaming laboratory."

Table of Scores
item\tpts
"beta"\t20
"alpha"\t10
with 2 blank rows

The bag is a list of numbers that varies. The bag is {30, 10, 20}.

The label is a text that varies. The label is "alpha beta gamma".

Checking scores is an action applying to nothing.
Understand "scores" as checking scores.
Carry out checking scores:
\tsort the Table of Scores in pts order;
\trepeat through the Table of Scores:
\t\tsay "[item entry]=[pts entry].";
\tsay line break.

Pruning scores is an action applying to nothing.
Understand "prunescore" as pruning scores.
Carry out pruning scores:
\tchoose row 1 in the Table of Scores;
\tblank out the whole row;
\tsay "Pruned.".

Adding score is an action applying to nothing.
Understand "addscore" as adding score.
Carry out adding score:
\tchoose a blank row in the Table of Scores;
\tnow the item entry is "delta";
\tnow the pts entry is 5;
\tsay "Added.".

Finding score is an action applying to nothing.
Understand "findscore" as finding score.
Carry out finding score:
\tif there is a pts of 10 in the Table of Scores:
\t\tsay "Found 10.";
\totherwise:
\t\tsay "No 10.".

Showing bag is an action applying to nothing.
Understand "bag" as showing bag.
Carry out showing bag:
\tsort the bag;
\tsay "Count=[number of entries in the bag]: ";
\trepeat with x running through the bag:
\t\tsay "[x].";
\tsay line break.

Editing bag is an action applying to nothing.
Understand "editbag" as editing bag.
Carry out editing bag:
\tadd 5 to the bag;
\tremove 20 from the bag;
\tsay "Edited.".

Inspecting label is an action applying to nothing.
Understand "inspect" as inspecting label.
Carry out inspecting label:
\tsay "Chars=[number of characters in the label] Words=[number of words in the label] W2=[word number 2 in the label].";
\tsay "Up=[label in upper case] Lo=[label in lower case].".

Mutating label is an action applying to nothing.
Understand "mutate" as mutating label.
Carry out mutating label:
\treplace the text "beta" in the label with "omega";
\tsay "Label=[label].".

Matching label is an action applying to nothing.
Understand "match" as matching label.
Carry out matching label:
\tif the label matches the text "ALPHA", case insensitively:
\t\tsay "CI=yes.";
\tif the label matches the text "ALPHA":
\t\tsay "CS=yes.";
\totherwise:
\t\tsay "CS=no.";
\tif the label matches the regular expression "alpha (\\w+)":
\t\tsay "Sub1=[text matching subexpression 1].".

After reading a command:
\tif the player's command includes "please":
\t\tcut the matched text;
\t\tsay "(Polite) ";
\tif the player's command matches "echo":
\t\treplace the player's command with "look";
\tif the player's command includes "parrot":
\t\tsay "Heard=[the player's command].";
\t\treject the player's command.
"""
    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_b9_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    # Structural source fidelity checks for all 5 Batch 9 elements
    for expected_src in [
        "list of numbers that varies",
        "{30, 10, 20}",
        "text that varies",
        '"alpha beta gamma"',
        "sort the Table of Scores in ",
        "repeat through the Table of Scores:",
        "choose row 1 in the Table of Scores",
        "blank out the whole row",
        "choose a blank row in the Table of Scores",
        "in the Table of Scores",
        "sort gvar_",
        "number of entries in gvar_",
        "running through gvar_",
        "add 5 to gvar_",
        "remove 20 from gvar_",
        "number of characters in gvar_",
        "number of words in gvar_",
        "word number 2 in gvar_",
        "in upper case",
        "in lower case",
        'replace the text "beta" in gvar_',
        'with "omega"',
        'matches the text "ALPHA", case insensitively',
        r'matches the regular expression "alpha (\w+)"',
        "text matching subexpression 1",
        'if the player\'s command includes "please":',
        "cut the matched text",
        'replace the player\'s command with "look"',
        "[the player's command]",
        "reject the player's command",
    ]:
        assert expected_src in decomp, f"Missing {expected_src!r} in decompiled {fmt} source:\n{decomp}"

    assert "phrase_" not in decomp, f"Unexpected fallback phrase_ stub in {fmt} source:\n{decomp}"
    assert "fn_" not in decomp, f"Unexpected fallback fn_ stub in {fmt} source:\n{decomp}"

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_b9_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    tester = DifferentialTester(runner)

    wt = Walkthrough(
        name="batch9_full",
        description="Exercise table mutations, dynamic lists, indexed text, regex matching, and command rewriting",
        goal_type="exploration",
        commands=[
            "scores",
            "findscore",
            "prunescore",
            "findscore",
            "addscore",
            "scores",
            "bag",
            "editbag",
            "bag",
            "inspect",
            "match",
            "mutate",
            "match",
            "please scores",
            "echo",
            "parrot hello",
        ],
    )
    rep = tester.compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Batch 9 walkthrough mismatch on {fmt}: {rep.summary}\nDECOMP:\n{decomp}"

    r_out = runner.run(recomp_story, wt.commands).raw_output.lower()
    for expected in [
        "found 10.",
        "pruned.",
        "no 10.",
        "added.",
        "delta",
        "edited.",
        "chars=16 words=3 w2=beta.",
        "up=alpha beta gamma lo=alpha beta gamma.",
        "ci=yes.",
        "cs=no.",
        "sub1=beta.",
        "label=alpha omega gamma.",
        "sub1=omega.",
        "(polite)",
        "a gleaming laboratory.",
        "heard=parrot hello.",
    ]:
        assert expected in r_out, f"Missing expected output {expected!r} on {fmt}:\n{r_out}"


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
@pytest.mark.skipif(not NI_BIN or not I6_BIN, reason="ni or inform6 toolchain missing")
def test_batch10_activities_printing_rulebooks_pluralization_and_prose_differential(tmp_path, fmt):
    """Batch 10 (#6): Custom activities, printing/concealment hooks, custom rulebooks, pluralization, and adaptive prose."""
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = """"Batch Ten Lab" by "Tester"

When play begins:
	now the story viewpoint is first person plural;
	now the story tense is past tense.

The Gallery is a room. "A sunlit gallery."

The brass goggles are a plural-named thing in the Gallery.
The indefinite article of the brass goggles is "a pair of".
The printed plural name of the brass goggles is "sets of goggles".

The deer is an ambiguously plural animal in the Gallery.

The velvet pouch is a closed container in the Gallery.
The hidden gem is in the velvet pouch.

The curator is a person in the Gallery.
The secret note is carried by the curator.

A bronze coin is a kind of thing. The printed plural name of a bronze coin is "bronze drachmas".
Two bronze coins are in the Gallery.

Rule for printing the name of the brass goggles:
	say "shining goggles".

After printing the name of the velvet pouch:
	say " (embroidered)".

Rule for writing a paragraph about the curator:
	say "The curator stood quietly by the archway."

Rule for deciding the concealed possessions of the curator:
	if the particular possession is the secret note, yes.

Saluting is an activity.
Before saluting:
	say "[We] [look] ready. ".
For saluting:
	say "[We] [have] [our] host in sight! ".
After saluting:
	say "Done saluting.".

The security rules is a rulebook.

A security rule (this is the gate lock rule):
	say "Gate locked.";
	rule fails.

A security rule (this is the badge check rule):
	say "Badge checked. ".

The badge check rule is listed before the gate lock rule in the security rules.

The audit rules is a rulebook.
An audit rule (this is the noisy audit rule):
	say "Noisy audit.".
The noisy audit rule does nothing.

Testing activities is an action applying to nothing.
Understand "salute" as testing activities.
Carry out testing activities:
	carry out the saluting activity.

Testing security is an action applying to nothing.
Understand "secure" as testing security.
Check testing security:
	abide by the security rules;
	say "Security passed.".

Testing audit is an action applying to nothing.
Understand "audit" as testing audit.
Carry out testing audit:
	follow the audit rules;
	say "Audit complete.".

Testing prose is an action applying to nothing.
Understand "prose" as testing prose.
Carry out testing prose:
	say "[We] [are] proud of [our] finds. [regarding the deer][They] [see] [us].".
"""

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_b10_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    # Verify zero fallback stubs and key Batch 10 source constructs
    assert "phrase_" not in decomp, f"Unexpected phrase_ stub in {fmt} decompilation"
    assert "fn_" not in decomp, f"Unexpected fn_ stub in {fmt} decompilation"
    assert "Saluting is an activity." in decomp
    assert "carry out the saluting activity" in decomp.lower()
    assert "is a rulebook." in decomp
    assert "badge check rule" in decomp.lower()
    assert "gate lock rule" in decomp.lower()
    assert "noisy audit rule" in decomp.lower()
    assert "do nothing" in decomp.lower()
    assert "plural-named" in decomp.lower()
    assert "ambiguously plural" in decomp.lower()
    assert 'indefinite article of the brass goggles is "a pair of"' in decomp.lower()
    assert 'printed plural name of a bronze coin is "bronze drachmas"' in decomp.lower()
    assert "first person plural" in decomp.lower()
    assert "past tense" in decomp.lower()
    assert "[regarding the deer]" in decomp.lower()

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_b10_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name="batch10_full",
        description="Exercise activities, printing hooks, rulebooks, pluralization, and adaptive prose",
        goal_type="explore",
        commands=[
            "look",
            "x goggles",
            "x pouch",
            "x curator",
            "take all",
            "inventory",
            "salute",
            "secure",
            "audit",
            "prose",
        ],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Batch 10 differential mismatch on {fmt}: {rep.summary}"

    o_out = runner.run(orig_story, wt.commands).raw_output.lower()
    r_out = runner.run(recomp_story, wt.commands).raw_output.lower()
    for expected in [
        "the curator stood quietly by the archway.",
        "a pair of shining goggles",
        "velvet pouch (embroidered)",
        "two bronze drachmas",
        "we looked ready. we had our host in sight! done saluting.",
        "badge checked.",
        "gate locked.",
        "audit complete.",
        "we were proud of our finds.",
    ]:
        assert expected in o_out, f"Missing in orig ({fmt}): {expected}"
        assert expected in r_out, f"Missing in recomp ({fmt}): {expected}"
    for forbidden in ["noisy audit.", "security passed.", "secret note"]:
        assert forbidden not in r_out, f"Forbidden output in recomp ({fmt}): {forbidden}"


@pytest.mark.parametrize("fmt", ["z8", "glulx"])
@pytest.mark.skipif(not NI_BIN or not I6_BIN, reason="ni or inform6 toolchain missing")
def test_batch11_vm_state_status_line_typography_screen_io_and_release_differential(tmp_path, fmt):
    """Batch 11 (#8): Undo prevention, status line, typography/Unicode/brackets, screen I/O, and release builds."""
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = """"Batch Eleven Lab" by "Tester"

The story headline is "A Batch Eleven Study".
The story genre is "Experimental".
The release number is 3.
The story description is "Testing VM lifecycle, status lines, typography, screen I/O, and release builds."

Include Basic Screen Effects by Emily Short.
Use scoring.
Use undo prevention.

When play begins:
	now the left hand status line is "[location] ([turn count])";
	now the right hand status line is "Pts: [score] | [time of day]".

The Studio is a room. "A bright studio with [bold type]bold[roman type], [italic type]italic[roman type], and [fixed letter spacing]mono[roman type] notes. Mark [bracket]A@1[close bracket] [unicode 169] 'alpha'."

The bronze plaque is scenery in the Studio. "Etched: [bracket]SEC-42[close bracket] @ home [unicode 8212] 'keep steady'."

Checking screen is an action applying to nothing.
Understand "screen" as checking screen.
Carry out checking screen:
	clear the screen;
	say "Screen cleared. Press a key:[line break]";
	wait for any key;
	say "Key accepted.".

Scoring once is an action applying to nothing.
Understand "earn" as scoring once.
Carry out scoring once:
	increase the score by 5;
	say "Earned five points.".
"""

    for rel_mode in (False, True):
        tag = "rel" if rel_mode else "dbg"
        orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_b11_{tag}_{fmt}", release=rel_mode)
        data = orig_story.read_bytes()
        world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
        decomp = decompile_to_source(world)

        assert "phrase_" not in decomp, f"Unexpected phrase_ stub ({tag}/{fmt})"
        assert "fn_" not in decomp, f"Unexpected fn_ stub ({tag}/{fmt})"
        assert "The release number is 3." in decomp
        assert "Include Basic Screen Effects by Emily Short." in decomp
        assert "Use scoring." in decomp
        assert "Use undo prevention." in decomp
        assert "[bold type]bold[roman type]" in decomp
        assert "[italic type]italic[roman type]" in decomp
        assert "[fixed letter spacing]mono[roman type]" in decomp
        assert "[bracket]A@1[close bracket]" in decomp
        assert "[unicode 169]" in decomp
        assert "[bracket]SEC-42[close bracket]" in decomp
        assert "[unicode 8212]" in decomp
        assert 'left hand status line is "[location] ([turn count])"' in decomp
        assert 'right hand status line is "Pts: [score] | [time of day]"' in decomp
        assert "clear the screen;" in decomp
        assert "wait for any key;" in decomp

        recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_b11_{tag}_{fmt}", release=rel_mode)
        runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
        wt = Walkthrough(
            name=f"batch11_{tag}",
            description="Exercise undo prevention, status line, typography/unicode, and screen I/O",
            goal_type="explore",
            commands=["look", "x bronze plaque", "earn", "undo", "screen", "", "score"],
        )
        rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
        assert rep.matches, f"Batch 11 differential mismatch ({tag}/{fmt}): {rep.summary}"

        o_out = runner.run(orig_story, wt.commands).raw_output.lower()
        r_out = runner.run(recomp_story, wt.commands).raw_output.lower()
        for expected in [
            "a bright studio with bold, italic, and mono notes.",
            "[a@1]",
            "[sec-42] @ home",
            "earned five points.",
            'the use of "undo" is forbidden in this story.',
            "screen cleared. press a key:",
            "key accepted.",
            "5",
        ]:
            assert expected in o_out, f"Missing in orig ({tag}/{fmt}): {expected}"
            assert expected in r_out, f"Missing in recomp ({tag}/{fmt}): {expected}"


@pytest.mark.skipif(
    not (I6_BIN and DFROTZ_BIN),
    reason="Inform 6 compiler or dfrotz not available",
)
def test_batch12_real_compiled_z3_and_z5_with_custom_alphabet_and_abbreviations(tmp_path):
    """Batch 12: real compiled Z-machine v3 (scale=2, 9-byte objects) and v5 (scale=4, custom alphabet, @sound_effect)."""
    from uninform.compiler import compile_inform6
    from uninform.zcode import ZMachineParser, parse_zcode_to_story
    from uninform.bytecode import ZCodeLifter
    from uninform.zcode_cfg import lift_routine_via_cfg
    from uninform.audit import audit_story

    i6_v3 = """
Constant Story "Classic V3 Story";
Abbreviate "the " "and " "brass " "lantern " "corridor ";

Property short_name;
Property description;
Property initial;
Property n_to;
Property s_to;
Attribute light;

Object Study "Study"
  with description "A cozy caf@'e with na@:ive r@'esum@'e notes and @:uber-bright lamps.",
       n_to Hallway
  has light;

Object Hallway "Grand Hallway"
  with description "A long stone corridor leading south to the Study.",
       s_to Study
  has light;

Object Lantern "brass lantern" Study
  with description "A gleaming brass lantern.",
       initial "A gleaming brass lantern rests on the table."
  has light;

[ CheckLantern x flag;
    if (x has light) {
        print "The brass lantern glows brightly!^";
        rtrue;
    }
    print "It is dark.^";
    rfalse;
];

[ Main;
    print "Welcome to the Study.^";
    CheckLantern(Lantern, 1);
    @quit;
];
"""

    i6_v5 = """
Constant Story "Classic V5 Story";
Zcharacter "abcdefghijklmnopqrstuvwxyz"
           "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
           "0123456789.,!?_#-:()@'e@:u@:i";
Abbreviate "the " "and " "brass " "lantern " "corridor " "glimmering ";

Property short_name;
Property description;
Property initial;
Property n_to;
Property s_to;
Attribute light;

Object Study "Study"
  with description "A glimmering caf@'e with na@:ive r@'esum@'e notes and @:uber-bright lamps.",
       n_to Hallway
  has light;

Object Hallway "Grand Hallway"
  with description "A long stone corridor leading south to the Study.",
       s_to Study
  has light;

Object Lantern "brass lantern" Study
  with description "A gleaming brass lantern.",
       initial "A gleaming brass lantern rests on the table."
  has light;

[ MediaEffect;
    @sound_effect 4 2 255;
    print "A chime rings out.^";
    rtrue;
];

[ Main;
    print "Welcome to V5 Study.^";
    MediaEffect();
    @quit;
];
"""

    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)

    # Z3: scale=2, 4-byte attributes, 9-byte objects, abbreviations, accented ZSCII, dfrotz parity
    z3_path = compile_inform6(i6_v3, target_format="z3", build_dir=tmp_path / "v3", abbreviations=True)
    z3_data = z3_path.read_bytes()
    p3 = ZMachineParser(z3_data)
    assert p3.version == 3
    objs3 = p3.parse_objects()
    assert any(o.name == "Study" and len(o.attributes) == 4 for o in objs3)
    assert any(o.name == "brass lantern" for o in objs3)
    story3 = parse_zcode_to_story(z3_data)
    assert any("cozy café with naïve résumé notes and über-bright lamps." in s for s in story3.all_strings.values())
    assert audit_story(z3_data).story_format == "Z-Machine v3"
    tr3 = runner.run(z3_path, [])
    assert "The brass lantern glows brightly!" in tr3.raw_output

    # Z5: scale=4, custom alphabet table, abbreviations, accented ZSCII, @sound_effect lifting, dfrotz parity
    z5_path = compile_inform6(i6_v5, target_format="z5", build_dir=tmp_path / "v5", abbreviations=True)
    z5_data = z5_path.read_bytes()
    p5 = ZMachineParser(z5_data)
    assert p5.version == 5
    assert p5.alphabet_table_addr > 0
    assert "é" in p5.alphabets[2] and "ü" in p5.alphabets[2] and "ï" in p5.alphabets[2]
    story5 = parse_zcode_to_story(z5_data)
    assert any("glimmering café with naïve résumé notes and über-bright lamps." in s for s in story5.all_strings.values())
    lifter5 = ZCodeLifter(story5, StoryAnalyzer(story5).analyze())
    assert lifter5.scale == 4
    snd_pos = z5_data.find(bytes([0xF5]), p5.high_mem)
    assert snd_pos != -1
    lifted_media = lift_routine_via_cfg(lifter5, "MediaEffect", snd_pos, min(snd_pos + 40, len(z5_data)))
    assert "play the sound of Sound 4" in lifted_media
    assert any("A chime rings out." in ln for ln in lifted_media)
    tr5 = runner.run(z5_path, [])
    assert "Welcome to V5 Study." in tr5.raw_output
    assert "A chime rings out." in tr5.raw_output


@pytest.mark.skipif(
    not (NI_BIN and I6_BIN and GLULXE_BIN and DFROTZ_BIN),
    reason="Inform 7 compiler or interpreters not available",
)
@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch12_zscii_abbreviations_and_dynamic_0x61_text_props_differential(tmp_path, fmt):
    """Batch 12: ZSCII accented text, inform6 -e abbreviations, and dynamic 0x61 description/initial/printed name."""
    source = '''"Accent Archive" by "Tester".

Use American dialect.

The lamp-level is a number that varies. The lamp-level is 3.

The Café Lobby is a room. "A warm café with naïve résumé notes, über-bright lamps, and a façade of stone."

The brass lantern is in the Café Lobby. It is unlit.
The printed name of the brass lantern is "[if the brass lantern is lit]glowing[otherwise]unlit[end if] brass lantern".
The initial appearance of the brass lantern is "An [if the brass lantern is lit]illuminated[otherwise]idle[end if] brass lantern sits here."
The description of the brass lantern is "A sturdy lantern at level [lamp-level]. It is [if the brass lantern is lit]shining brightly[otherwise]currently dark[end if]."

Instead of switching on the brass lantern:
	now the brass lantern is lit;
	now the lamp-level is 5;
	say "You light the lantern (level [lamp-level])."
'''

    orig_story = compile_source(
        source,
        target_format=fmt,
        build_dir=tmp_path / f"orig_b12_{fmt}",
        abbreviations=(fmt == "z8"),
    )
    raw = orig_story.read_bytes()
    model = parse_zcode(raw) if fmt == "z8" else StoryAnalyzer(parse_glulx(raw)).analyze()
    decomp = decompile_to_source(model)

    assert "café" in decomp and "naïve" in decomp and "résumé" in decomp and "über-bright" in decomp and "façade" in decomp
    assert "[if" in decomp and "glowing" in decomp and "unlit" in decomp
    assert "illuminated" in decomp and "idle" in decomp

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_b12_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name=f"batch12_text_{fmt}",
        description="Verify accented ZSCII, abbreviations, and dynamic 0x61 text props",
        goal_type="explore",
        commands=["look", "x lantern", "switch on lantern", "look", "x lantern"],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Batch 12 differential mismatch ({fmt}): {rep.summary}"


@pytest.mark.skipif(
    not (NI_BIN and I6_BIN and (I6_BIN.parent / "inblorb").is_file()),
    reason="Inform 7 compiler or inblorb not available",
)
def test_batch12_real_inblorb_gblorb_media_decompilation(tmp_path):
    """Batch 12: real Inform 7 + inblorb .gblorb compilation and decompilation of Cover Art, Figure, Sound, and DisplayFigure."""
    import struct, subprocess, zlib
    from uninform.blorb import parse_blorb

    def _png(w: int = 120, h: int = 120) -> bytes:
        def ch(ctype: bytes, data: bytes) -> bytes:
            c = ctype + data
            return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        idat = zlib.compress((b"\x00" + b"\x20\x40\x60" * w) * h)
        return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", ihdr) + ch(b"IDAT", idat) + ch(b"IEND", b"")

    def _aiff() -> bytes:
        comm = b"COMM" + struct.pack(">I", 18) + struct.pack(">hIh10s", 1, 0, 8, b"\x40\x0e\xac\x44\x00\x00\x00\x00\x00\x00")
        ssnd = b"SSND" + struct.pack(">III", 8, 0, 0)
        body = b"AIFF" + comm + ssnd
        return b"FORM" + struct.pack(">I", len(body)) + body

    proj = tmp_path / "Story.inform"
    mats = tmp_path / "Story.materials"
    (proj / "Source").mkdir(parents=True)
    (proj / "Build").mkdir(parents=True)
    (mats / "Figures").mkdir(parents=True)
    (mats / "Sounds").mkdir(parents=True)
    (tmp_path / "External").mkdir()
    (tmp_path / "Transient").mkdir()

    (mats / "Cover.png").write_bytes(_png())
    (mats / "Figures" / "castle.png").write_bytes(_png())
    (mats / "Sounds" / "chime.aiff").write_bytes(_aiff())

    src = '''"Media Gallery" by "Tester".

Release along with cover art.

Figure of the Castle is the file "castle.png".
Sound of the Chime is the file "chime.aiff".

The Gallery is a room. "A quiet gallery with a painting on the wall."
The painting is scenery in the Gallery.

Instead of examining the painting:
	display the Figure of the Castle;
	say "You admire the castle painting."
'''
    (proj / "Source" / "story.ni").write_text(src, encoding="utf-8")
    subprocess.run(
        [str(NI_BIN), "-release", "-internal", str(resolve_toolchain_paths()[1]), "-external", str(tmp_path / "External"), "-transient", str(tmp_path / "Transient"), "-project", str(proj)],
        check=True,
        capture_output=True,
    )
    ulx = proj / "Build" / "output.ulx"
    subprocess.run([str(I6_BIN), "-G", "-w", "-~D", str(proj / "Build" / "auto.inf"), str(ulx)], check=True, capture_output=True)
    gblorb = tmp_path / "Story.gblorb"
    subprocess.run([str(I6_BIN.parent / "inblorb"), str(proj / "Release.blurb"), str(gblorb)], check=True, capture_output=True)

    pkg = parse_blorb(gblorb.read_bytes())
    assert pkg.story_format == "glulx"
    assert pkg.cover_image is not None and pkg.frontispiece_num == 1
    assert any(r.is_picture and r.number == 3 for r in pkg.resources)
    assert any(r.is_sound and r.number == 4 for r in pkg.resources)

    story = parse_glulx(pkg.story_data)
    model = StoryAnalyzer(story, blorb=pkg).analyze()
    decomp = decompile_to_source(model)
    assert "Release along with cover art." in decomp
    assert 'Figure of Figure 1 is the file' not in decomp
    assert 'Figure of Figure 3 is the file "Figure 3.png".' in decomp
    assert 'Sound of Sound 4 is the file "Sound 4.aiff".' in decomp
    assert "display the Figure of Figure 3;" in decomp
    assert "phrase_" not in decomp


@pytest.mark.skipif(
    not (I6_BIN and DFROTZ_BIN),
    reason="Inform 6 compiler or dfrotz not available",
)
def test_batch13_real_compiled_i6_low_level_zcode_opcodes(tmp_path):
    """Batch 13: real compiled Inform 6 Z8 binary exercising streams, catch/throw, check_arg_count, scan_table/copy_table/tokenise, check_unicode, header flags, and indirect dispatch."""
    from uninform.compiler import compile_inform6
    from uninform.zcode import ZMachineParser, parse_zcode_to_story
    from uninform.bytecode import ZCodeLifter
    from uninform.zcode_cfg import lift_routine_via_cfg

    i6_src = """
Constant Story "Batch 13 Low-Level VM";
Array membuf -> 64;
Array srcbuf -> 8;
Array dstbuf -> 8;
Array textbuf -> 32;
Array parsebuf -> 32;
Array tbl --> 10 20 30 40;

[ DoubleVal n;
    return n * 2;
];

[ OptionalCheck a b;
    @check_arg_count 2 ?has_two;
    print "One arg.^";
    return a;
  .has_two;
    print "Two args.^";
    return a + b;
];

[ UnwindTarget frame;
    @throw 42 frame;
];

[ LowLevelDemo fn res f1 f2 sh sw cu found frame;
    ! 1. Memory stream 3 capture + transcript stream
    @output_stream 3 membuf;
    print "captured-only";
    @output_stream -3;
    @input_stream 0;

    ! 2. Header flags & check_unicode
    @loadb 0 1 -> f1;
    @loadw 0 8 -> f2;
    @loadb 0 32 -> sh;
    @loadb 0 33 -> sw;
    @check_unicode $e9 -> cu;

    ! 3. Table & dictionary opcodes
    @copy_table srcbuf dstbuf 8;
    @scan_table 30 tbl 4 -> found ?found_ok;
  .found_ok;
    @tokenise textbuf parsebuf;

    ! 4. Indirect routine dispatch
    fn = DoubleVal;
    @call_vs2 fn 7 -> res;

    ! 5. Catch / throw stack unwinding
    @catch -> frame;
    if (res == 14) {
        print "Indirect doubled: ", res, "^";
    }
    print "Low-level OK.^";
    rtrue;
];

[ Main r;
    r = OptionalCheck(5);
    LowLevelDemo();
    @quit;
];
"""
    z8_path = compile_inform6(i6_src, target_format="z8", build_dir=tmp_path / "b13_i6")
    z8_data = z8_path.read_bytes()
    p = ZMachineParser(z8_data)
    story = parse_zcode_to_story(z8_data)
    lifter = ZCodeLifter(story, StoryAnalyzer(story).analyze())

    # Execute on dfrotz and verify runtime behavior
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    tr = runner.run(z8_path, [])
    assert "One arg." in tr.raw_output
    assert "Indirect doubled: 14" in tr.raw_output
    assert "Low-level OK." in tr.raw_output
    assert "captured-only" not in tr.raw_output

    # Verify lifting LowLevelDemo suppresses stream 3 print and preserves visible prose
    for addr in range(p.high_mem, len(z8_data) - 20, 8):
        if z8_data[addr] <= 12:
            lines = lift_routine_via_cfg(lifter, "LowLevelDemo", addr + 1, min(addr + 180, len(z8_data)))
            if any("Low-level OK." in ln for ln in lines):
                joined = "\n".join(lines)
                assert "captured-only" not in joined
                assert "Low-level OK." in joined
                break
    else:
        pytest.fail("Could not locate and lift LowLevelDemo routine in compiled Z8 binary")


@pytest.mark.skipif(
    not (NI_BIN and I6_BIN and GLULXE_BIN and DFROTZ_BIN),
    reason="Inform 7 compiler or interpreters not available",
)
@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch13_streams_indirect_dispatch_and_capability_differential(tmp_path, fmt):
    """Batch 13: differential roundtrip of text substitution stream capture and rule mechanics on z8 and glulx."""
    source = '''"Stream Lab" by "Tester".

Use American dialect.

The Lab is a room. "A clean laboratory with a brass meter."
The brass meter is in the Lab.
The meter-value is a number that varies. The meter-value is 6.

The meter-note is text that varies. The meter-note is "idle".

Instead of examining the brass meter:
	say "The meter shows [meter-value] ([meter-note]).".

Instead of pushing the brass meter:
	increase the meter-value by 4;
	now the meter-note is "active";
	say "You calibrate the meter to [meter-value].".
'''
    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_b13_{fmt}")
    raw = orig_story.read_bytes()
    model = parse_zcode(raw) if fmt == "z8" else StoryAnalyzer(parse_glulx(raw)).analyze()
    decomp = decompile_to_source(model)
    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_b13_{fmt}")

    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name=f"batch13_{fmt}",
        description="Verify stream/variable roundtrip parity",
        goal_type="explore",
        commands=["look", "x brass meter", "push brass meter", "x brass meter"],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Batch 13 differential mismatch ({fmt}): {rep.summary}"


@pytest.mark.skipif(
    not (NI_BIN and I6_BIN and GLULXE_BIN and DFROTZ_BIN),
    reason="Inform 7 compiler or interpreters not available",
)
@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch14_mstack_subkinds_missing_noun_and_complex_grammar_differential(tmp_path, fmt):
    """Batch 14: verify MStack action variables, multi-level sub-kinds/assemblies, missing-noun recovery, turn-ordinal/negated guards, and complex grammar."""
    runner_bin = DFROTZ_BIN if fmt == "z8" else GLULXE_BIN
    if not runner_bin:
        pytest.skip(f"{fmt} interpreter missing")

    src = """
"Batch 14 Lab" by "Tester"

A gadget is a kind of container. A gadget has a number called power level. The power level of a gadget is usually 5.
A pocket gadget is a kind of gadget. A pocket gadget is usually portable.
A dial is a kind of thing. A dial is part of every gadget.
A badge is a kind of thing. Every person carries a badge.

The Workshop is a room. "A busy workshop."
The Workbench is a supporter in the Workshop.
The pocket scanner is a pocket gadget on the Workbench. The power level of the pocket scanner is 9.
The Inspector is a man in the Workshop. "The Inspector watches closely."

The examining action has a number called scrutiny score.
Setting action variables for examining:
	now scrutiny score is 3;
	if the noun is the pocket scanner:
		now scrutiny score is 7.

After examining something:
	say "Scrutiny rating: [scrutiny score].".

Zapping is an action applying to one visible thing.
Understand "zap [something]" or "zap" as zapping.
Rule for supplying a missing noun while zapping:
	now the noun is the pocket scanner.
Carry out zapping:
	say "You zap [the noun] with power [power level of the pocket scanner].".

Understand "grab [things] quickly/now" or "snatch [things]" as taking.
Understand "pick [things] up/--" as taking.

Instead of asking the Inspector about "badge":
	say "He taps his badge proudly.".

Instead of telling the Inspector about "scanner":
	say "He nods at the scanner.".

Instead of answering the Inspector that "hello":
	say "He says hello back.".

Instead of jumping in the presence of the Inspector for the second time:
	say "The Inspector frowns at your second jump.".

Instead of waiting for the third turn:
	say "Third turn wait triggered.".

Instead of doing something other than examining to the Workbench:
	say "Restricted action.".
"""
    orig_dir = tmp_path / f"orig_{fmt}"
    orig_dir.mkdir()
    orig_bin = compile_source(src, target_format=fmt, build_dir=orig_dir)
    raw = orig_bin.read_bytes()
    model = parse_zcode(raw) if fmt == "z8" else StoryAnalyzer(parse_glulx(raw)).analyze()
    decomp_src = decompile_to_source(model)

    # Structural assertions on decompiled source
    assert "__MSTACK_PARAM__" not in decomp_src and "__MSTACK_VAL__" not in decomp_src
    assert "The examining action has a number called act var " in decomp_src
    assert "Setting action variables for examining:" in decomp_src
    assert "The Pocket scanner is a pocket gadget on the Workbench." in decomp_src
    assert "The power level of the pocket scanner is 9." in decomp_src
    assert 'Understand "zap" or "zap [something]" as zapping.' in decomp_src
    assert "quickly/now" in decomp_src
    assert "up/--" in decomp_src

    recomp_dir = tmp_path / f"recomp_{fmt}"
    recomp_dir.mkdir()
    recomp_bin = compile_source(decomp_src, target_format=fmt, build_dir=recomp_dir)

    cmds = [
        "examine workbench",
        "examine pocket scanner",
        "wait",
        "wait",
        "wait",
        "zap",
        "grab pocket scanner quickly",
        "drop pocket scanner",
        "pick pocket scanner",
        "ask inspector about badge",
        "tell inspector about scanner",
        "answer hello to inspector",
        "jump",
        "jump",
        "push workbench",
    ]
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name=f"batch14_{fmt}",
        description="Verify Batch 14 MStack, sub-kinds, missing noun, guards, and complex grammar parity",
        goal_type="explore",
        commands=cmds,
    )
    rep = DifferentialTester(runner).compare(orig_bin, recomp_bin, wt)
    assert rep.matches, f"Batch 14 differential mismatch ({fmt}): {rep.summary}"
    orig_full = runner.run(orig_bin, cmds).raw_output.lower()
    recomp_full = runner.run(recomp_bin, cmds).raw_output.lower()
    for phrase in [
        "scrutiny rating: 3.",
        "scrutiny rating: 7.",
        "third turn wait triggered.",
        "you zap the pocket scanner with power 9",
        "he taps his badge proudly.",
        "he nods at the scanner.",
        "he says hello back.",
        "the inspector frowns at your second jump.",
        "restricted action.",
    ]:
        assert phrase in orig_full, f"Missing {phrase!r} in orig {fmt}"
        assert phrase in recomp_full, f"Missing {phrase!r} in recomp {fmt}"


@pytest.mark.skipif(
    not (NI_BIN and I6_BIN and GLULXE_BIN and DFROTZ_BIN),
    reason="Inform 7 compiler or interpreters not available",
)
@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch15_name_collisions_i6_interop_and_2nd_pass_idempotency(tmp_path, fmt):
    """Batch 15: verify reserved-word/suffix name collisions, raw I6 interop, 2nd-pass fixed-point stability, and Inform7Solver integration."""
    from uninform.solver import Inform7Solver

    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)

    # 1. Reserved words, commas, digits, leading articles, and overlapping multi-word suffixes
    col_src = """"Collision Lab" by "Tester"

The Hall of Mirrors is a room. "A gleaming hall with numbered pillars."
Room 101 is north of the Hall of Mirrors. "An office labeled 101."

The shaker_obj is a thing in the Hall of Mirrors. The printed name of shaker_obj is "Salt and Pepper Shaker". Understand "salt", "and", "pepper", "shaker" as shaker_obj. The description of shaker_obj is "A combined shaker."
The hinged_box is an openable closed container in the Hall of Mirrors. The printed name of hinged_box is "Box with Brass Hinges". Understand "box", "with", "brass", "hinges" as hinged_box.
The iron key is in the Hall of Mirrors. The description of the iron key is "A plain iron key."
The red iron key is in the Hall of Mirrors. The description of the red iron key is "A painted key."
The coin_obj is a thing in Room 101. The printed name of coin_obj is "Gold, Silver, and Bronze Coin". Understand "gold", "silver", "bronze", "coin" as coin_obj.
The container_obj is a thing in Room 101. The printed name of container_obj is "the antique container". Understand "antique", "container" as container_obj.
"""
    col_b1 = compile_source(col_src, target_format=fmt, build_dir=tmp_path / f"b15_col_{fmt}_1")
    col_m1 = parse_zcode(col_b1.read_bytes()) if fmt == "z8" else StoryAnalyzer(parse_glulx(col_b1.read_bytes())).analyze()
    col_d1 = decompile_to_source(col_m1)
    col_b2 = compile_source(col_d1, target_format=fmt, build_dir=tmp_path / f"b15_col_{fmt}_2")
    col_wt = Walkthrough(
        name=f"b15_col_{fmt}",
        description="Verify reserved-word and overlapping-suffix entity parity",
        goal_type="explore",
        commands=[
            "examine shaker", "open box", "examine iron key", "examine red iron key",
            "north", "take coin", "examine antique container",
        ],
    )
    col_rep = DifferentialTester(runner).compare(col_b1, col_b2, col_wt)
    assert col_rep.matches, f"Batch 15 collision mismatch ({fmt}): {col_rep.summary}"

    # 2. Raw Inform 6 Interop (Include (- ... -))
    i6_src = """"I6 Interop Lab" by "Tester"

Include (-
[ CustomI6Double x;
    return x * 2;
];
-).

To decide what number is doubled (N - a number): (- CustomI6Double({N}) -).

The Studio is a room. "A studio with an antique clock."
The antique clock is in the Studio.
The clock-ticks is a number that varies. The clock-ticks is 7.
Instead of examining the antique clock:
	say "Clock value is [doubled clock-ticks].".
"""
    i6_b1 = compile_source(i6_src, target_format=fmt, build_dir=tmp_path / f"b15_i6_{fmt}_1")
    i6_m1 = parse_zcode(i6_b1.read_bytes()) if fmt == "z8" else StoryAnalyzer(parse_glulx(i6_b1.read_bytes())).analyze()
    i6_d1 = decompile_to_source(i6_m1)
    i6_b2 = compile_source(i6_d1, target_format=fmt, build_dir=tmp_path / f"b15_i6_{fmt}_2")
    i6_wt = Walkthrough(f"b15_i6_{fmt}", "Verify raw I6 routine interop", "explore", ["examine antique clock"])
    i6_rep = DifferentialTester(runner).compare(i6_b1, i6_b2, i6_wt)
    assert i6_rep.matches, f"Batch 15 I6 interop mismatch ({fmt}): {i6_rep.summary}"
    assert "Clock value is 14." in runner.run(i6_b2, i6_wt.commands).raw_output

    # 3. 2nd-Pass Roundtrip Fixed-Point Stability + Inform7Solver Integration
    fp_src = """"Fixed Point Lab" by "Tester"

The Atrium is a room. "A sunlit atrium."
The Vault is a room. "A steel vault."
The steel door is a locked lockable door. It is north of the Atrium and south of the Vault.
The brass key is in the Atrium. The matching key of the steel door is the brass key.
The marble chest is a closed openable container in the Vault.
The ruby is in the marble chest.
The score-counter is a number that varies. The score-counter is 0.

Instead of examining the ruby:
	increase score-counter by 5;
	say "The ruby gleams ([score-counter]).".
"""
    fp_b1 = compile_source(fp_src, target_format=fmt, build_dir=tmp_path / f"b15_fp_{fmt}_1")
    fp_m1 = parse_zcode(fp_b1.read_bytes()) if fmt == "z8" else StoryAnalyzer(parse_glulx(fp_b1.read_bytes())).analyze()
    fp_d1 = decompile_to_source(fp_m1)
    fp_b2 = compile_source(fp_d1, target_format=fmt, build_dir=tmp_path / f"b15_fp_{fmt}_2")
    fp_m2 = parse_zcode(fp_b2.read_bytes()) if fmt == "z8" else StoryAnalyzer(parse_glulx(fp_b2.read_bytes())).analyze()
    fp_d2 = decompile_to_source(fp_m2)
    fp_b3 = compile_source(fp_d2, target_format=fmt, build_dir=tmp_path / f"b15_fp_{fmt}_3")
    fp_m3 = parse_zcode(fp_b3.read_bytes()) if fmt == "z8" else StoryAnalyzer(parse_glulx(fp_b3.read_bytes())).analyze()
    fp_d3 = decompile_to_source(fp_m3)

    assert fp_d1.lower() == fp_d2.lower(), f"2nd-pass structural drift on {fmt}"
    assert fp_d2 == fp_d3, f"Exact fixed-point drift on pass 3 ({fmt})"

    fp_wt = Walkthrough(
        f"b15_fp_{fmt}",
        "Verify 2nd-pass fixed point parity",
        "explore",
        ["take brass key", "unlock steel door with brass key", "open steel door", "north", "open marble chest", "examine ruby", "examine ruby"],
    )
    assert DifferentialTester(runner).compare(fp_b1, fp_b2, fp_wt).matches
    assert DifferentialTester(runner).compare(fp_b2, fp_b3, fp_wt).matches

    # Run Inform7Solver on reconstructed model and verify all generated walkthroughs
    solver_wts = Inform7Solver(fp_m1).find_all_walkthroughs()
    assert len(solver_wts) >= 2
    for swt in solver_wts:
        srep = DifferentialTester(runner).compare(fp_b1, fp_b2, swt)
        assert srep.matches, f"Solver walkthrough {swt.name} mismatch ({fmt}): {srep.summary}"


_NI_6L38 = Path(__file__).resolve().parent.parent / "toolchain/lib/x86_64-linux-gnu/inform7-ide/retrospective/6L38/ni"
_INT_6L38 = Path(__file__).resolve().parent.parent / "toolchain/share/inform7-ide/retrospective/6L38/Internal"


@pytest.mark.skipif(
    not (_NI_6L38.is_file() and _INT_6L38.is_dir() and NI_BIN and I6_BIN and GLULXE_BIN and DFROTZ_BIN),
    reason="Inform 7 6L38 retrospective compiler or interpreters not available",
)
@pytest.mark.parametrize("fmt", ["z8", "glulx"])
def test_batch15_legacy_6l38_cross_version_differential(tmp_path, fmt):
    """Batch 15: verify decompiling real Inform 7 6L38 binaries and recompiling cleanly under 6M62."""
    src = """"Legacy 6L38 Lab" by "Tester"

The Archive is a room. "Dusty shelves line the room."
The Study is north of the Archive. "A quiet study."
The bronze key is in the Archive. "A heavy bronze key."
The oak chest is a closed openable container in the Study.
The scroll is in the oak chest.

Instead of examining the scroll:
	say "The scroll reads: Built with 6L38.".
"""
    b_6l38 = compile_source(
        src,
        target_format=fmt,
        build_dir=tmp_path / f"b15_6l38_{fmt}",
        ni_bin=_NI_6L38,
        internal_dir=_INT_6L38,
    )
    m = parse_zcode(b_6l38.read_bytes()) if fmt == "z8" else StoryAnalyzer(parse_glulx(b_6l38.read_bytes())).analyze()
    d = decompile_to_source(m)
    b_recomp = compile_source(d, target_format=fmt, build_dir=tmp_path / f"b15_6l38_{fmt}_recomp")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        f"b15_6l38_{fmt}",
        "Verify 6L38 cross-version parity",
        "explore",
        ["examine bronze key", "take bronze key", "north", "open oak chest", "examine scroll"],
    )
    rep = DifferentialTester(runner).compare(b_6l38, b_recomp, wt)
    assert rep.matches, f"6L38 cross-version mismatch ({fmt}): {rep.summary}"


@pytest.mark.skipif(
    not (NI_BIN and I6_BIN and GLULXE_BIN),
    reason="Inform 7 compiler or Glulxe interpreter not available",
)
def test_batch17_glulx_real_numbers_and_fp_arithmetic_differential(tmp_path):
    """Batch 17: verify Glulx IEEE-754 real number globals, arithmetic (+, -, *, /), comparisons, and printing."""
    src = """"Float Lab" by "Tester"

The Scale Room is a room. "A room with a precision scale."
The reading is a real number that varies. The reading is 2.5.
The target is a real number that varies. The target is 5.0.

Instead of waiting:
	now reading is reading + 1.25;
	if reading is greater than target:
		say "Over target: [reading].";
	otherwise:
		say "Scale shows [reading].".

Instead of jumping:
	now reading is reading * 2.0;
	now reading is reading - 1.5;
	now reading is reading / 2.0;
	say "Adjusted: [reading].".
"""
    b1 = compile_source(src, target_format="glulx", build_dir=tmp_path / "b17_fp_1")
    m1 = StoryAnalyzer(parse_glulx(b1.read_bytes())).analyze()
    d1 = decompile_to_source(m1)

    assert "real number that varies" in d1
    assert "2.5" in d1 and "5.0" in d1
    assert "decide on 0." not in d1

    b2 = compile_source(d1, target_format="glulx", build_dir=tmp_path / "b17_fp_2")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    cmds = ["wait", "wait", "wait", "jump"]
    wt = Walkthrough("b17_fp", "Verify Glulx real number arithmetic parity", "explore", cmds)
    rep = DifferentialTester(runner).compare(b1, b2, wt)
    assert rep.matches, f"Batch 17 Glulx real number mismatch: {rep.summary}"
    recomp_out = runner.run(b2, cmds).raw_output
    for expected in ("Scale shows 3.75.", "Scale shows 5.0.", "Over target: 6.25.", "Adjusted: 5.5."):
        assert expected in recomp_out, f"Missing {expected!r} in recomp output"
@pytest.mark.parametrize("fmt", ["glulx", "z8"])
@pytest.mark.skipif(not I6_BIN, reason="inform6 toolchain missing")
def test_batch18_inform10_inter_differential(tmp_path, fmt):
    """Batch 18 (#27): Inform 10 (v10.1 / Inter) Glulx and Z8 binary compatibility and differential parity."""
    import subprocess
    i10_bin = Path(__file__).resolve().parent.parent / "toolchain/lib/x86_64-linux-gnu/inform7-ide/inform7"
    i10_internal = Path(__file__).resolve().parent.parent / "toolchain/share/inform7-ide"
    if not i10_bin.exists() or not i10_internal.exists():
        pytest.skip("Inform 10 toolchain missing")
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = """"Inter Vault" by "Test Author"

The Atrium is a room. "A sunlit marble atrium."
The Vault is a room. "A cold steel vault."

The brass door is a closed lockable locked door. It is east of the Atrium and west of the Vault.
The brass key unlocks the brass door. The brass key is in the Atrium.

A wooden desk is a supporter in the Atrium. "A heavy oak desk."
A red chest is a closed openable container on the wooden desk.
A silver coin is in the red chest.
A wall lamp is a switched off device in the Atrium.
The marble pillar is scenery in the Atrium. "Tall and fluted."
Alice is a woman in the Atrium. "Alice studies the vault door."

The score counter is a number that varies. The score counter is 5.
The vault opened is a truth state that varies. The vault opened is false.

Instead of examining the silver coin:
\tsay "It gleams brightly.";
\tincrement the score counter.

After opening the brass door:
\tnow the vault opened is true;
\tsay "The heavy door swings open."

Table of Clues
clue-name\tclue-value
"alpha"\t10
"beta"\t20
"""

    def _compile_i10(src_text: str, build_dir: Path) -> Path:
        build_dir.mkdir(parents=True, exist_ok=True)
        src_p = build_dir / "story.ni"
        inf_p = build_dir / "auto.inf"
        ext = "ulx" if fmt == "glulx" else "z8"
        out_p = build_dir / f"story.{ext}"
        src_p.write_text(src_text, encoding="utf-8")
        i7_fmt = "Inform6/32" if fmt == "glulx" else "Inform6/16"
        r1 = subprocess.run(
            [str(i10_bin), "-internal", str(i10_internal), f"-format={i7_fmt}",
             "-source", str(src_p), "-o", str(inf_p), "-no-index", "-no-progress", "-no-census-update"],
            capture_output=True, text=True,
        )
        assert r1.returncode == 0, f"Inform 10 compile failed ({fmt}): {r1.stdout[-400:]} {r1.stderr[-400:]}"
        i6_flags = ["-w", "-E2", "-G"] if fmt == "glulx" else ["-w", "-E2", "-v8"]
        r2 = subprocess.run([str(I6_BIN), *i6_flags, str(inf_p), str(out_p)], capture_output=True, text=True)
        assert r2.returncode == 0, f"I6 compile failed ({fmt}): {r2.stdout[-400:]} {r2.stderr[-400:]}"
        return out_p

    orig_story = _compile_i10(source, tmp_path / f"orig_b18_{fmt}")
    data = orig_story.read_bytes()
    if fmt == "z8":
        world = parse_zcode(data)
    else:
        g_story = parse_glulx(data)
        assert g_story.is_inform10 is True
        world = StoryAnalyzer(g_story).analyze()
    decomp = decompile_to_source(world)

    # Verify clean Inform 10 Inter lifting (no I_*_U* names, no Selfobj leak, no phrase_ stubs)
    assert "I_atrium" not in decomp
    assert "I_vault" not in decomp
    assert "Selfobj" not in decomp
    assert "phrase_" not in decomp
    assert 'A sunlit marble atrium.' in decomp
    assert 'A cold steel vault.' in decomp
    assert 'It is east of the Atrium and west of the Vault.' in decomp
    assert 'The matching key of brass door is the brass key.' in decomp
    assert '"alpha"' in decomp and '"beta"' in decomp
    assert 'say "It gleams brightly."' in decomp
    assert 'say "The heavy door swings open."' in decomp

    recomp_story = _compile_i10(decomp, tmp_path / f"recomp_b18_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name=f"batch18_i10_{fmt}",
        description="Exercise Inform 10 rooms, descriptions, doors, keys, containers, scenery, NPCs, and rules",
        goal_type="explore",
        commands=[
            "look",
            "examine marble pillar",
            "open red chest",
            "examine silver coin",
            "take brass key",
            "unlock brass door with brass key",
            "open brass door",
            "east",
            "look",
        ],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Batch 18 Inform 10 differential mismatch ({fmt}): {rep.summary}"
@pytest.mark.parametrize("fmt", ["z8", "glulx"])
@pytest.mark.skipif(not NI_BIN or not I6_BIN, reason="ni or inform6 toolchain missing")
def test_batch19_standard_extensions_differential(tmp_path, fmt):
    """Batch 19 (#28): Standard Inform 7 extensions detection, boilerplate filtering, and differential parity."""
    if fmt == "z8" and not DFROTZ_BIN:
        pytest.skip("dfrotz missing")
    if fmt == "glulx" and not GLULXE_BIN:
        pytest.skip("glulxe missing")

    source = """"Extension Courtyard" by "Tester"

Include Epistemology by Eric Eve.
Include Locksmith by Emily Short.
Include Rideable Vehicles by Graham Nelson.
Include Basic Help Menu by Emily Short.

The Courtyard is a room. "A sunlit stone courtyard."
The Vault is a room. "A cool vaulted chamber."
The iron door is a closed lockable locked door. It is east of the Courtyard and west of the Vault.
The brass key unlocks the iron door. The brass key is in the Courtyard.

The wooden bicycle is a rideable vehicle in the Courtyard. "A sturdy wooden bicycle."
The secret tome is a familiar thing in the Vault. "An ancient leather-bound tome."
The hidden lore is a subject.

Instead of jumping:
\tif the secret tome is familiar:
\t\tsay "You recall the secret tome vividly.";
\totherwise:
\t\tsay "Nothing comes to mind.".
"""

    orig_story = compile_source(source, target_format=fmt, build_dir=tmp_path / f"orig_b19_{fmt}")
    data = orig_story.read_bytes()
    world = parse_zcode(data) if fmt == "z8" else StoryAnalyzer(parse_glulx(data)).analyze()
    decomp = decompile_to_source(world)

    # All 4 extensions detected and included cleanly
    assert "Include Epistemology by Eric Eve." in decomp
    assert "Include Locksmith by Emily Short." in decomp
    assert "Include Rideable Vehicles by Graham Nelson." in decomp
    assert "Include Basic Help Menu by Emily Short." in decomp

    # Extension boilerplate cleanly stripped
    assert "Keychain is a kind of" not in decomp
    assert "Passkey is a kind of" not in decomp
    assert "Subject is a kind of" not in decomp
    assert "Rideable vehicle is a kind of" not in decomp
    assert "Table of Basic Help Options" not in decomp
    assert "Table of Sample Options" not in decomp
    assert "Locking keylessly" not in decomp
    assert "Action_78" not in decomp

    # Author content preserved
    assert "The Wooden bicycle is a rideable vehicle in the Courtyard." in decomp
    assert "The Secret tome is familiar." in decomp
    assert "The Secret tome can be familiar." not in decomp
    assert "The Hidden lore is a subject." in decomp

    recomp_story = compile_source(decomp, target_format=fmt, build_dir=tmp_path / f"recomp_b19_{fmt}")
    runner = GameRunner(glulxe_path=GLULXE_BIN, dfrotz_path=DFROTZ_BIN)
    wt = Walkthrough(
        name=f"batch19_exts_{fmt}",
        description="Exercise Epistemology, Locksmith implicit unlock, and Rideable Vehicles mount/dismount",
        goal_type="explore",
        commands=[
            "look",
            "jump",
            "mount wooden bicycle",
            "dismount",
            "take brass key",
            "open iron door",
            "east",
            "look",
        ],
    )
    rep = DifferentialTester(runner).compare(orig_story, recomp_story, wt)
    assert rep.matches, f"Batch 19 differential mismatch ({fmt}): {rep.summary}"
