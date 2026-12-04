# __main__.py allows this library to be used with `python -m aclpubcheck`
import os
import sys

from .formatchecker import main as check_main


def _finish_stderr() -> None:
    """At the executable boundary, keep a failed fd 2 flush from overriding exit status."""
    if sys.stderr is None:
        return
    try:
        sys.stderr.flush()
    except ValueError:  # already closed; there is no pending buffer to drain
        return
    except OSError:
        if sys.stderr.fileno() != 2:
            raise
        # Only the CLI owns this process-level redirection. The library main never
        # changes descriptors. Retarget fd 2 so interpreter shutdown can drain any
        # remaining diagnostic buffer without replacing the real 0/1/2/130 result.
        null_fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null_fd, 2)
        finally:
            if null_fd != 2:
                os.close(null_fd)


def main() -> int | None:
    """Installed and module CLI entry; library callers use formatchecker.main."""
    try:
        return check_main()
    finally:
        _finish_stderr()


if __name__ == "__main__":
    sys.exit(main())
