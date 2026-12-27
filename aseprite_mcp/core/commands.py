import atexit
import contextvars
import os
import re
import signal
import shutil
import subprocess
import tempfile

import dotenv

from . import lockguard

_ENV_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
dotenv.load_dotenv(dotenv_path=_ENV_PATH)


def lua_escape(s: str) -> str:
    """Escape a string for safe embedding inside a Lua double-quoted string literal."""
    return (
        s.replace("\\", "\\\\")
         .replace('"', '\\"')
         .replace("\n", "\\n")
         .replace("\r", "\\r")
         .replace("\0", "\\0")
    )


def missing(path: str, what: str = "File") -> str:
    """"File x not found"; a relative path also names the absolute path tried and the server's folder."""
    msg = f"{what} {path} not found"
    if not os.path.isabs(path):
        msg += f" (tried {os.path.abspath(path)}; the server runs in {os.getcwd()}; use an absolute path)"
    return msg


def reject_traversal(path: str) -> str | None:
    """Reject parent-directory traversal in a user-supplied path.

    Returns an error message string when the path contains a `..`
    component, or None when the path looks safe.

    The check works on normalized path components, so it does not
    false-positive on filenames like `foo..bar.aseprite` (the previous
    `'..' in path` substring check did). Absolute paths and tilde
    expansion are not rejected here: this function targets traversal
    only, not access scoping.
    """
    parts = os.path.normpath(path).replace("\\", "/").split("/")
    if ".." in parts:
        return "Invalid filename: parent directory traversal not allowed"
    return None


_user_folder: str | None = None


def aseprite_env() -> dict[str, str]:
    """Environment for a batch run, with a private Aseprite user folder.

    Batch runs must not share ~/.config/aseprite with each other or with the
    user's open Aseprite window: they would load every installed extension
    (whose start-up scripts may delete files) and overwrite each other's
    session data. Set ASEPRITE_USER_FOLDER yourself to use a fixed folder.
    """
    global _user_folder
    env = os.environ.copy()
    if env.get("ASEPRITE_USER_FOLDER"):
        return env
    if _user_folder is None or not os.path.isdir(_user_folder):
        _user_folder = tempfile.mkdtemp(prefix="aseprite-mcp-")
        atexit.register(shutil.rmtree, _user_folder, ignore_errors=True)
        _clean_up_on_signals()
    env["ASEPRITE_USER_FOLDER"] = _user_folder
    return env


def _clean_up_on_signals() -> None:
    """atexit does not run on SIGTERM (how a client stops the server): remove the folder first."""
    def handler(signum, frame):
        shutil.rmtree(_user_folder, ignore_errors=True)
        previous = previous_handlers[signum]
        if callable(previous):
            return previous(signum, frame)
        signal.signal(signum, signal.SIG_DFL)   # default action: the process ends by this signal
        os.kill(os.getpid(), signum)

    previous_handlers = {}
    for name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, name)
        try:
            previous = signal.signal(sig, handler)
        except ValueError:      # not the main thread: only atexit
            return
        previous_handlers[sig] = previous
        if previous == signal.SIG_IGN:      # a background job started with SIGINT ignored stays so
            signal.signal(sig, previous)


# Aseprite prints these and still exits 0 when a save does not happen.
_SAVE_FAILED = re.compile(r"Error saving \"(?P<a>.+?)\" file, it's read-only"
                          r"|Cannot save file (?P<b>.+?) in the given location")


def failed_save(output: str) -> str | None:
    """"cannot write <file>: read-only file or folder" when Aseprite's output reports a save that did not happen."""
    m = _SAVE_FAILED.search(output)
    return m and f"cannot write {m['a'] or m['b']}: read-only file or folder"


# The server's call layer sets a list here; a script's "NOTE:<text>" lines go into it and are
# appended to the tool's reply (direct Python calls have no list: the notes are dropped).
call_notes: contextvars.ContextVar[list | None] = contextvars.ContextVar("call_notes", default=None)


def _take_notes(output: str) -> str:
    """Remove the NOTE: lines from a script's output and file them under the running call."""
    if "NOTE:" not in output:
        return output
    notes = call_notes.get()
    keep = []
    for line in output.splitlines(keepends=True):
        if line.startswith("NOTE:"):
            if notes is not None and line[5:].strip() not in notes:
                notes.append(line[5:].strip())
        else:
            keep.append(line)
    return "".join(keep)


class AsepriteCommand:
    """Helper class for running Aseprite commands."""
    
    @staticmethod
    def run_command(args):
        """Run an Aseprite command with proper error handling.
        
        Args:
            args: List of command arguments
            
        Returns:
            tuple: (success, output) where success is a boolean and output is the command output
        """
        with lockguard.around_run(args) as run:
            if run.refusal:
                return False, run.refusal
            try:
                cmd = [os.getenv('ASEPRITE_PATH', 'aseprite')] + run.args
                result = subprocess.run(cmd, check=True, capture_output=True, text=True, env=aseprite_env())
                why, stdout = run.done(result.stdout)
                why = why or failed_save(stdout + run.shown(result.stderr))
                return (False, why) if why else (True, _take_notes(stdout))
            except subprocess.CalledProcessError as e:
                # a Lua error() exits non-zero and is printed on stdout as "<script>.lua:<line>: <message>"
                why, stdout = run.done(e.stdout or "", killed=max(0, -e.returncode))
                lua = re.search(r"\.lua:\d+: (.+)", stdout)
                return False, why or run.shown(e.stderr) or (lua.group(1).strip() if lua else stdout)
    
    @staticmethod
    def execute_lua_script(script_content, filename=None):
        """Execute a Lua script in Aseprite.
        
        Args:
            script_content: Lua script code to execute
            filename: Optional filename to open before executing script
            
        Returns:
            tuple: (success, output)
        """
        # Create a temporary file for the script
        with tempfile.NamedTemporaryFile(suffix='.lua', delete=False, mode='w') as tmp:
            tmp.write(script_content)
            script_path = tmp.name
        
        try:
            args = ["--batch"]
            if filename and os.path.exists(filename):
                args.append(filename)
            args.extend(["--script", script_path])
            
            success, output = AsepriteCommand.run_command(args)
            return success, output
        finally:
            # Clean up the temporary script file
            os.remove(script_path)

    @staticmethod
    def execute_lua_script_checked(script_content, filename=None):
        """Execute a Lua script and surface in-script errors.

        Scripts using this helper signal failure by printing a line
        starting with "ERROR:" (batch-mode scripts cannot affect the
        process exit code from Lua).

        Returns:
            tuple: (success, output) where output is the error message
            when an ERROR: line was printed, or the raw stdout otherwise.
        """
        success, output = AsepriteCommand.execute_lua_script(script_content, filename)
        if not success:
            return False, output
        for line in output.splitlines():
            if line.startswith("ERROR:"):
                return False, line[len("ERROR:"):]
        return True, output
