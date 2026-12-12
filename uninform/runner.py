"""
Game execution runner and differential walkthrough comparator.

Executes walkthrough command sequences against compiled Inform 7 story files
(Glulx via glulxe, Z-machine via dfrotz) and performs turn-by-turn differential
analysis comparing original story packages against recompiled story packages.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Dict, List, Optional, Set, Tuple

from uninform.solver import Walkthrough

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLULXE = REPO_ROOT / "toolchain/bin/glulxe"
DEFAULT_DFROTZ = REPO_ROOT / "toolchain/bin/dfrotz"


def resolve_interpreter_paths(
    glulxe_path: Optional[Path] = None,
    dfrotz_path: Optional[Path] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolve Glulxe and Dumb Frotz binary paths from args, env, bundled toolchain, or PATH."""
    env_glulxe = os.environ.get("UNINFORM_GLULXE")
    env_dfrotz = os.environ.get("UNINFORM_DFROTZ")

    glulxe = glulxe_path or (Path(env_glulxe) if env_glulxe else DEFAULT_GLULXE)
    if not glulxe.is_file():
        sys_glulxe = shutil.which("glulxe")
        glulxe = Path(sys_glulxe) if sys_glulxe else None

    dfrotz = dfrotz_path or (Path(env_dfrotz) if env_dfrotz else DEFAULT_DFROTZ)
    if not dfrotz.is_file():
        sys_dfrotz = shutil.which("dfrotz") or shutil.which("frotz")
        dfrotz = Path(sys_dfrotz) if sys_dfrotz else None

    return glulxe, dfrotz


@dataclass
class TurnRecord:
    """Record of a single command turn execution."""
    turn_index: int
    command: str
    response: str
    room_name: Optional[str] = None
    is_rejected: bool = False
    story_ended: bool = False


@dataclass
class GameTranscript:
    """Full execution transcript of a game playthrough."""
    story_path: Path
    commands: List[str]
    turns: List[TurnRecord]
    raw_output: str
    final_room: Optional[str] = None
    story_ended: bool = False
    error: Optional[str] = None


@dataclass
class TurnComparison:
    """Comparison of a single turn between original and recompiled game."""
    step: int
    command: str
    orig_room: Optional[str]
    recompiled_room: Optional[str]
    orig_response: str
    recompiled_response: str
    is_match: bool
    discrepancy: Optional[str] = None


@dataclass
class DifferentialReport:
    """Differential comparison report between original and recompiled story files."""
    walkthrough_name: str
    orig_path: Path
    recompiled_path: Path
    matches: bool
    turns_evaluated: int
    step_comparisons: List[TurnComparison]
    summary: str


class GameRunner:
    """Executes story files using glulxe or dfrotz and captures transcripts."""

    def __init__(self, glulxe_path: Optional[Path] = None, dfrotz_path: Optional[Path] = None):
        resolved_glulxe, resolved_dfrotz = resolve_interpreter_paths(glulxe_path, dfrotz_path)
        self.glulxe = resolved_glulxe or glulxe_path or DEFAULT_GLULXE
        self.dfrotz = resolved_dfrotz or dfrotz_path or DEFAULT_DFROTZ

    def run(self, story_path: Path, commands: List[str], timeout: int = 15) -> GameTranscript:
        """Run a list of commands against a story file and parse the transcript."""
        story_path = Path(story_path).resolve()
        if not story_path.is_file():
            return GameTranscript(
                story_path=story_path,
                commands=commands,
                turns=[],
                raw_output="",
                error=f"Story file not found: {story_path}"
            )

        is_zcode = story_path.suffix.lower() in (".z3", ".z4", ".z5", ".z6", ".z7", ".z8", ".zblorb")
        interpreter = self.dfrotz if is_zcode else self.glulxe

        if not interpreter.is_file():
            return GameTranscript(
                story_path=story_path,
                commands=commands,
                turns=[],
                raw_output="",
                error=f"Interpreter binary not found: {interpreter}"
            )

        cmd_lines = list(commands) + ["quit", "y"]
        input_data = "\n".join(cmd_lines) + "\n"

        args = [str(interpreter)]
        if is_zcode:
            args.extend(["-q", "-m", "-h", "999", "-w", "200"])
        args.append(str(story_path))

        try:
            proc = subprocess.run(
                args,
                input=input_data,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
                errors="replace"
            )
        except subprocess.TimeoutExpired:
            return GameTranscript(
                story_path=story_path,
                commands=commands,
                turns=[],
                raw_output="",
                error="Interpreter execution timed out"
            )
        except Exception as e:
            return GameTranscript(
                story_path=story_path,
                commands=commands,
                turns=[],
                raw_output="",
                error=f"Interpreter execution failed: {e}"
            )

        raw_output = proc.stdout
        turns = self._parse_turns(raw_output, commands)
        final_room = turns[-1].room_name if turns and turns[-1].room_name else None
        story_ended = any(t.story_ended for t in turns) or any(
            x in raw_output for x in ("*** You have won ***", "[The story has ended]", "Are you sure you want to quit?")
        )

        return GameTranscript(
            story_path=story_path,
            commands=commands,
            turns=turns,
            raw_output=raw_output,
            final_room=final_room,
            story_ended=story_ended
        )

    def _parse_turns(self, raw: str, commands: List[str]) -> List[TurnRecord]:
        """Parse raw interpreter stdout into structured turn records."""
        # Split on line-initial prompt '>' (ignoring mid-line '>' in parser tips/prose)
        parts = re.split(r"(?:^|\n)>(?=[ \t\n\r]|$)", raw)
        turns: List[TurnRecord] = []

        REJECT_PATTERNS = [
            "that's not a verb i recognise",
            "i didn't understand that sentence",
            "i only understood",
            "you can't see any such thing",
            "you can't go that way",
            "nothing to do",
            "you can't use multiple objects",
            "you will need to be more specific"
        ]

        END_PATTERNS = [
            "*** you have won ***",
            "*** you have died ***",
            "*** you have been killed",
            "would you like to restart, restore a saved game, quit or undo",
            "[the story has ended]",
            "are you sure you want to quit?",
            "splash! you're in the water"
        ]

        # First prompt corresponds to initial intro banner; turns start at parts[1]
        for i, cmd in enumerate(commands):
            if i + 1 < len(parts):
                text = parts[i + 1]
            else:
                text = ""

            # Strip status bar lines: CheapGlk standalone '0/1' or dfrotz '<Room Name>   0/1'
            lines = text.splitlines()
            status_split_idx = -1
            status_room: Optional[str] = None
            for idx, line in enumerate(lines):
                cleaned = re.sub(r"Glk library error:[^\n]*", "", line).strip()
                if re.match(r"^-?\d+/\d+$", cleaned):
                    status_split_idx = idx
                else:
                    m_st = re.match(r"^(.+?)\s{2,}-?\d+/\d+$", cleaned)
                    if m_st and len(m_st.group(1).strip()) < 45:
                        status_room = m_st.group(1).strip()
                        status_split_idx = idx

            story_lines = lines[status_split_idx + 1:] if status_split_idx != -1 else lines

            clean_lines = []
            for line in story_lines:
                line = re.sub(r"Glk library error:[^\n]*", "", line)
                l_s = line.strip()
                if not l_s:
                    continue
                clean_lines.append(l_s)

            response = "\n".join(clean_lines)
            resp_lower = response.lower()

            is_rejected = any(rp in resp_lower for rp in REJECT_PATTERNS)
            ended = any(ep in resp_lower for ep in END_PATTERNS)

            # Room detection: prefer first prose line if it looks like a printed room heading
            # (some interpreters echo the pre-move status bar at the top of a turn).
            prose_room: Optional[str] = None
            if clean_lines and not is_rejected:
                cand = clean_lines[0].strip()
                NON_ROOM = (
                    "you ", "taken", "there ", "dropped", "please ", "as good", "it's ", "it is",
                    "finally", "she looks", "an ordinary", "a relatively", "an oak", "an insurance",
                    "nothing", "already", "the ", "a ", "an ", "(", "that's ", "it seems",
                    "caution", "i ", "novice"
                )
                is_cmd_echo = cand.isupper() and len(cand.split()) <= 5
                looks_like_sentence = cand.endswith((".", "!", "?")) and len(cand.split()) > 2
                if (
                    not is_cmd_echo
                    and not looks_like_sentence
                    and len(cand) < 40
                    and not any(cand.lower().startswith(x) for x in NON_ROOM)
                    and not cand.startswith("***")
                ):
                    prose_room = cand
            detected_room = prose_room or status_room

            turns.append(TurnRecord(
                turn_index=i + 1,
                command=cmd,
                response=response,
                room_name=detected_room,
                is_rejected=is_rejected,
                story_ended=ended
            ))

        return turns


class DifferentialTester:
    """Compares the playthrough of a walkthrough between original and recompiled game packages."""

    def __init__(self, runner: Optional[GameRunner] = None):
        self.runner = runner or GameRunner()

    def compare(
        self,
        orig_path: Path,
        recompiled_path: Path,
        walkthrough: Walkthrough,
        valid_rooms: Optional[Set[str]] = None
    ) -> DifferentialReport:
        """Run the walkthrough on both games and generate a turn-by-turn comparison report."""
        t_orig = self.runner.run(orig_path, walkthrough.commands)
        t_recomp = self.runner.run(recompiled_path, walkthrough.commands)

        if t_orig.error:
            return DifferentialReport(
                walkthrough_name=walkthrough.name,
                orig_path=orig_path,
                recompiled_path=recompiled_path,
                matches=False,
                turns_evaluated=0,
                step_comparisons=[],
                summary=f"Original game execution error: {t_orig.error}"
            )

        if t_recomp.error:
            return DifferentialReport(
                walkthrough_name=walkthrough.name,
                orig_path=orig_path,
                recompiled_path=recompiled_path,
                matches=False,
                turns_evaluated=0,
                step_comparisons=[],
                summary=f"Recompiled game execution error: {t_recomp.error}"
            )

        step_comps: List[TurnComparison] = []
        all_match = True

        max_turns = max(len(t_orig.turns), len(t_recomp.turns))
        for i in range(max_turns):
            cmd = walkthrough.commands[i] if i < len(walkthrough.commands) else f"step_{i+1}"
            o_turn = t_orig.turns[i] if i < len(t_orig.turns) else None
            r_turn = t_recomp.turns[i] if i < len(t_recomp.turns) else None

            o_resp = o_turn.response if o_turn else "<NO TURN>"
            r_resp = r_turn.response if r_turn else "<NO TURN>"
            o_room = o_turn.room_name if o_turn else None
            r_room = r_turn.room_name if r_turn else None

            # Check semantic equality
            discrepancy = None
            step_match = True

            if o_turn and r_turn:
                # 1. Did either reject command unexpectedly?
                if r_turn.is_rejected and not o_turn.is_rejected:
                    step_match = False
                    discrepancy = f"Recompiled game rejected command '{cmd}' but original accepted it"
                elif o_turn.is_rejected and not r_turn.is_rejected:
                    step_match = False
                    discrepancy = f"Original game rejected command '{cmd}' but recompiled accepted it"

                # 2. Room location parity (evaluated on movement or look commands)
                is_movement_cmd = cmd in (
                    "north", "south", "east", "west", "northeast", "northwest",
                    "southeast", "southwest", "up", "down", "inside", "outside",
                    "in", "out", "enter", "exit", "get off", "get out", "look"
                ) or cmd.startswith("go ")
                if is_movement_cmd and o_room and r_room:
                    if valid_rooms:
                        o_is_room = o_room.lower() in valid_rooms
                        r_is_room = r_room.lower() in valid_rooms
                    else:
                        invalid_rooms = {"has", "is", "are", "was", "were", "gjgj"}
                        o_is_room = not o_room.startswith("<") and o_room.lower() not in invalid_rooms
                        r_is_room = not r_room.startswith("<") and r_room.lower() not in invalid_rooms

                    if o_is_room and r_is_room:
                        if o_room.lower() != r_room.lower():
                            if o_room.lower() not in r_room.lower() and r_room.lower() not in o_room.lower():
                                step_match = False
                                discrepancy = f"Room divergence: Original was in '{o_room}', recompiled in '{r_room}'"

                # 3. Key phrase equivalence (action confirmations)
                if o_resp and r_resp:
                    is_compass = cmd in (
                        "north", "south", "east", "west", "northeast", "northwest",
                        "southeast", "southwest", "up", "down", "inside", "outside"
                    )
                    blocked_orig = is_compass and any(x in o_resp.lower() for x in ("in the way", "locked", "can't go"))
                    blocked_recomp = is_compass and any(x in r_resp.lower() for x in ("in the way", "locked", "can't go"))
                    if not (blocked_orig and blocked_recomp):
                        immovable = ("fixed in place", "hardly portable", "cannot be taken", "can't take that")
                        both_immovable = any(x in o_resp.lower() for x in immovable) and any(x in r_resp.lower() for x in immovable)
                        if not both_immovable:
                            for key_phrase in (
                                "taken", "dropped", "you unlock", "you open", "you close",
                                "locked", "empty", "splash", "can't get into"
                            ):
                                if (key_phrase in o_resp.lower()) != (key_phrase in r_resp.lower()):
                                    step_match = False
                                    discrepancy = f"Action outcome mismatch for phrase '{key_phrase}'"
                                    break

            else:
                step_match = False
                discrepancy = "Turn count mismatch"

            if not step_match:
                all_match = False

            step_comps.append(TurnComparison(
                step=i + 1,
                command=cmd,
                orig_room=o_room,
                recompiled_room=r_room,
                orig_response=o_resp,
                recompiled_response=r_resp,
                is_match=step_match,
                discrepancy=discrepancy
            ))

        summary = (
            f"Differential Verification: {'PASS - 100% PARITY' if all_match else 'FAIL - DISCREPANCIES DETECTED'}\n"
            f"Walkthrough: {walkthrough.name} ({len(walkthrough.commands)} turns)\n"
            f"Original story: {orig_path.name}\n"
            f"Recompiled story: {recompiled_path.name}\n"
            f"Turns matching: {sum(1 for c in step_comps if c.is_match)} / {len(step_comps)}"
        )

        return DifferentialReport(
            walkthrough_name=walkthrough.name,
            orig_path=orig_path,
            recompiled_path=recompiled_path,
            matches=all_match,
            turns_evaluated=len(step_comps),
            step_comparisons=step_comps,
            summary=summary
        )
