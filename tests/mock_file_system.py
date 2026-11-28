# -*- coding: utf-8 -*-

"""
A generic in-memory file system for testing.

:class:`MockFileSystem` is a plain component: it holds no mount point
and no global state. The code that enables the mocks, usually a test
fixture, decides where to mount an instance (see :func:`mount`) and
for how long it stays alive.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import errno
import io
import logging
import os
import types
from collections.abc import Callable, Iterator


# the real file system functions, captured before any mock takes effect
_open = open
_walk = os.walk
_isdir = os.path.isdir
_isfile = os.path.isfile
_exists = os.path.exists
_mkdir = os.mkdir
_makedirs = os.makedirs
_abspath = os.path.abspath

_logger = logging.getLogger(__name__)


class MockFile:
    """A file node of the tree.

    A file is a plain object holding its content as bytes in the
    ``content`` attribute; it is not a stream. Streams over the
    content are created by :meth:`MockFileSystem.open`.

    Parameters
    ----------
    content : bytes, default=b""
        The initial content of the file.
    """

    def __init__(self, content: bytes = b"") -> None:
        self.content: bytes = content


class MockFileSystem:
    """A simple in-memory file system.

    The file system is a tree: directory nodes are dicts and file
    nodes are :class:`MockFile` objects, so ``isinstance(node,
    MockFile)`` tells a file from a directory. All paths handed to
    the public methods are relative to the root of the tree and are
    decomposed with :func:`os.path.split`, so paths built with
    :func:`os.path.join` work as expected: forward slashes are
    accepted on every platform, while backslashes are ordinary
    characters on POSIX and separators only on Windows.

    The class does not know about mount points or lifecycles; the
    caller decides where to expose the tree (see :func:`mount`) and
    when to create and discard instances.
    """

    def __init__(self) -> None:
        self._root: dict[str, dict | MockFile] = {}

    @staticmethod
    def _segments(path: str | os.PathLike) -> list[str]:
        """Decompose a path into its segments.

        Segments are collected bottom-up with :func:`os.path.split`,
        keeping the file system root marker (e.g. ``"/"``, ``"\\"`` or
        ``"X:\\"``) as the first segment of absolute paths. No
        separator normalization happens: mixed separators work as far
        as :func:`os.path.split` understands them, which is always
        the case on Windows and only holds forward slashes on POSIX.

        Parameters
        ----------
        path : str
            The path to decompose.

        Returns
        -------
        list of str
            The path segments, from the outermost one on.
        """

        path = os.fspath(path)
        parts = []
        while path:
            path, tail = os.path.split(path)
            if tail:
                parts.append(tail)
            else:
                # os.path.split reached the file system root
                parts.append(path)
                break

        parts.reverse()
        return parts

    @classmethod
    def _name_segments(cls, path: str | os.PathLike) -> list[str]:
        """Decompose a path into segments without the root marker.

        Parameters
        ----------
        path : str
            The path to decompose, absolute or relative.

        Returns
        -------
        list of str
            The path segments, from the outermost one on, without the
            file system root marker.
        """

        parts = cls._segments(path)
        if parts and parts[0].endswith(("/", "\\")):
            parts = parts[1:]

        return parts

    def _node(self, path: str | os.PathLike) -> dict | MockFile | None:
        """Return the tree node of a path.

        Parameters
        ----------
        path : str
            A path relative to the root of the tree.

        Returns
        -------
        dict or MockFile or None
            The node of the path, or None if it does not exist.
        """

        node = self._root
        for part in self._name_segments(path):
            if not isinstance(node, dict):
                return None

            node = node.get(part)
            if node is None:
                return None

        return node

    def _ensure_dir(self, path: str | os.PathLike) -> dict:
        """Return the directory node of a path, creating missing dirs.

        Parameters
        ----------
        path : str
            A path relative to the root of the tree.

        Returns
        -------
        dict
            The directory node of the path.

        Raises
        ------
        FileExistsError
            If a non-final segment of the path holds a file.
        """

        node = self._root
        for part in self._name_segments(path):
            child = node.get(part)
            if child is None:
                child = {}
                node[part] = child
            elif not isinstance(child, dict):
                raise FileExistsError(
                    errno.EEXIST, "File exists on the directory path", path
                )

            node = child

        return node

    def add_file(self, path: str | os.PathLike, content: bytes) -> None:
        """Add a file and its missing parent dirs to the tree.

        Missing directories on the path are created on the fly, like
        :meth:`makedirs` does for the parents. Overwrites are allowed
        anywhere on the path: an existing file on the directory path
        is replaced by a directory, and an existing node at the target
        path is replaced by the new file, logging a warning about
        every replacement.

        Parameters
        ----------
        path : str
            A file path relative to the root of the tree.
        content : bytes
            The content of the file.
        """

        path = os.fspath(path)
        parts = self._name_segments(path)
        if not parts:
            raise IsADirectoryError(errno.EISDIR, "Is a directory", path)

        node = self._root
        for i, part in enumerate(parts[:-1]):
            child = node.get(part)
            if isinstance(child, MockFile):
                replaced = os.sep.join(parts[:i + 1])
                _logger.warning(
                    "adding %r replaces the file node of %r "
                    "with a directory",
                    path,
                    replaced,
                )
                child = {}
                node[part] = child
            elif child is None:
                child = {}
                node[part] = child

            node = child

        if parts[-1] in node:
            _logger.warning(
                "adding %r overwrites an existing node", path
            )

        node[parts[-1]] = MockFile(content)

    def isdir(self, path: str | os.PathLike) -> bool:
        """Tell whether a path holds a directory of the tree."""

        return isinstance(self._node(path), dict)

    def isfile(self, path: str | os.PathLike) -> bool:
        """Tell whether a path holds a file of the tree."""

        return isinstance(self._node(path), MockFile)

    def exists(self, path: str | os.PathLike) -> bool:
        """Tell whether a path holds a node of the tree."""

        return self._node(path) is not None

    def mkdir(self, path: str | os.PathLike, mode: int = 0o777) -> None:
        """Create a directory, like :func:`os.mkdir`.

        Unlike :meth:`makedirs`, missing parent directories are not
        created.

        Parameters
        ----------
        path : str
            A directory path relative to the root of the tree.
        mode : int, default=0o777
            Ignored, kept for signature compatibility with
            :func:`os.mkdir`.

        Raises
        ------
        FileNotFoundError
            If the parent directory does not exist.
        NotADirectoryError
            If a segment of the parent path holds a file.
        FileExistsError
            If the target path already holds a node.
        """

        path = os.fspath(path)
        parts = self._name_segments(path)
        if not parts:
            raise FileNotFoundError(
                errno.ENOENT, "No such file or directory", path
            )

        parent = self._node(os.sep.join(parts[:-1]))
        if parent is None:
            raise FileNotFoundError(
                errno.ENOENT, "No such file or directory", path
            )
        if not isinstance(parent, dict):
            raise NotADirectoryError(errno.ENOTDIR, "Not a directory", path)
        if parts[-1] in parent:
            raise FileExistsError(errno.EEXIST, "File exists", path)

        parent[parts[-1]] = {}

    def makedirs(
        self,
        path: str | os.PathLike,
        mode: int = 0o777,
        exist_ok: bool = False,
    ) -> None:
        """Create a directory and its missing parents, like
        :func:`os.makedirs`.

        Parameters
        ----------
        path : str
            A directory path relative to the root of the tree.
        mode : int, default=0o777
            Ignored, kept for signature compatibility with
            :func:`os.makedirs`.
        exist_ok : bool, default=False
            Whether to tolerate existing target directories.

        Raises
        ------
        FileExistsError
            If the target exists and ``exist_ok`` is false, or if a
            non-final segment of the path holds a file.
        """

        path = os.fspath(path)
        if not exist_ok and self.exists(path):
            raise FileExistsError(errno.EEXIST, "File exists", path)

        self._ensure_dir(path)

    def open(
        self,
        path: str | os.PathLike,
        mode: str = "r",
        *args,
        **kwargs,
    ) -> io.IOBase:
        """Open a file of the tree, mimicking :func:`open`.

        The returned streams operate on a copy of the content of the
        file node: read modes return a read-only handle, write modes
        empty the content like the truncating modes of :func:`open`
        and return a read-write handle that stores its content into
        the node when closed, creating missing parent directories on
        the fly. Only the encoding-related keyword arguments affect
        the text streams, the rest are ignored.

        Known deviations from :func:`open`:

        - the appending, the exclusive creation and the updating
          modes (``"a"``, ``"x"``, ``"r+"``, ``"w+"`` etc.) are not
          supported and raise :exc:`ValueError`
        - concurrent write handles of the same file do not see each
          other's content; the handle closed last stores its own
          content into the file node
        - the text encoding defaults to the locale encoding, like
          the real :func:`open` does

        Parameters
        ----------
        path : str
            A file path relative to the root of the tree.
        mode : str, default="r"
            The open mode: exactly one of ``"r"`` and ``"w"``,
            combined with an optional ``"t"`` or ``"b"`` flavor, like
            the reading and the truncating writing modes of
            :func:`open`.
        *args, **kwargs
            Keyword arguments accepted by :func:`open`; only
            ``encoding``, ``errors`` and ``newline`` are honored.

        Returns
        -------
        io.IOBase
            A readable or writable in-memory stream over the file
            node.

        Raises
        ------
        FileNotFoundError
            If the path does not exist in a read mode.
        IsADirectoryError
            If the path holds a directory.
        ValueError
            If the mode is not supported.
        """

        # the appending, the exclusive creation and the updating
        # modes are not supported by the mock
        if (
            set(mode) - set("rwtb")
            or len(set(mode) & {"r", "w"}) != 1
            or len(set(mode) & {"t", "b"}) == 2
        ):
            raise ValueError(f"invalid mode {mode!r} for the mock file system")

        write_mode = "w" in mode
        binary = "b" in mode

        path = os.fspath(path)
        node = self._node(path)
        if write_mode:
            parts = self._name_segments(path)
            if not parts:
                raise IsADirectoryError(errno.EISDIR, "Is a directory", path)

            if node is None:
                node = MockFile()
                parent = self._ensure_dir(os.sep.join(parts[:-1]))
                parent[parts[-1]] = node

            if isinstance(node, dict):
                raise IsADirectoryError(errno.EISDIR, "Is a directory", path)

            handle = _File(node, read_only=False)
            # empty the file, like the write modes of open
            handle.seek(0)
            handle.truncate()
        else:
            if node is None:
                raise FileNotFoundError(
                    errno.ENOENT, "No such file or directory", path
                )
            if not isinstance(node, MockFile):
                raise IsADirectoryError(errno.EISDIR, "Is a directory", path)

            handle = _File(node, read_only=True)

        if binary:
            return handle

        return io.TextIOWrapper(
            handle,
            encoding=kwargs.get("encoding", None),
            errors=kwargs.get("errors", None),
            newline=kwargs.get("newline", None),
        )

    def walk(
        self,
        top: str | os.PathLike,
        topdown: bool = True,
        onerror: Callable[[OSError], object] | None = None,
        followlinks: bool = False,
    ) -> Iterator[tuple[str, list[str], list[str]]]:
        """Walk the tree like :func:`os.walk`.

        Directory and file names are yielded in sorted order for
        reproducibility. Walking a missing path yields nothing, like
        :func:`os.walk` does.

        Parameters
        ----------
        top : str
            A directory path relative to the root of the tree.
        topdown : bool, default=True
            Whether to yield a directory before its subdirectories.
        onerror : callable, optional
            Called with the error instance when ``top`` cannot be
            walked, like the argument of :func:`os.walk`.
        followlinks : bool, default=False
            Ignored, kept for signature compatibility with
            :func:`os.walk`.

        Yields
        ------
        tuple
            ``(top, dirnames, filenames)`` tuples, like
            :func:`os.walk`.
        """

        top = os.fspath(top)
        node = self._node(top)
        if node is None:
            if onerror is not None:
                onerror(
                    FileNotFoundError(
                        errno.ENOENT, "No such file or directory", top
                    )
                )
            return

        if isinstance(node, dict):
            yield from self._walk(top, node, topdown)

    def _walk(
        self,
        top: str,
        node: dict,
        topdown: bool,
    ) -> Iterator[tuple[str, list[str], list[str]]]:
        """Yield the (top, dirnames, filenames) tuples of a subtree."""

        dirnames = sorted(
            name for name, child in node.items() if isinstance(child, dict)
        )
        filenames = sorted(
            name for name, child in node.items()
            if isinstance(child, MockFile)
        )
        if topdown:
            yield top, dirnames, filenames

        for name in dirnames:
            yield from self._walk(os.path.join(top, name), node[name], topdown)

        if not topdown:
            yield top, dirnames, filenames


class _File(io.BytesIO):
    """A stream over a file node of the tree, returned by open.

    The stream operates on a copy of the content of its file node:
    read-only handles reject writes, read-write handles store their
    content into the file when closed, like a file on disk flushed
    on close. Reopening a file after its handle is closed sees the
    written content.

    Parameters
    ----------
    f : MockFile
        The file node the handle points to.
    read_only : bool, default=False
        Whether the handle rejects writes.
    """

    def __init__(self, f: MockFile, read_only: bool = False) -> None:
        super().__init__(f.content)
        self._file: MockFile = f
        self._read_only = read_only

    def writable(self) -> bool:
        """Tell whether the handle accepts writes."""

        return not self._read_only

    def write(self, data: bytes) -> int:
        """Write bytes into the stream.

        Parameters
        ----------
        data : bytes
            The bytes to write at the current position.

        Returns
        -------
        int
            The number of bytes written.

        Raises
        ------
        io.UnsupportedOperation
            If the handle is read-only.
        """

        if self._read_only:
            raise io.UnsupportedOperation("file not writable")

        return super().write(data)

    def close(self) -> None:
        """Close the stream, updating the content of the file node."""

        if not self.closed and not self._read_only:
            self._file.content = self.getvalue()

        super().close()


def mount(file_system: MockFileSystem, mount_point: str) -> types.SimpleNamespace:
    """Bind routing functions of a mock file system to a mount point.

    The returned functions replace the file system functions
    :func:`open`, :func:`os.walk`, :func:`os.path.isdir`,
    :func:`os.path.isfile`, :func:`os.path.exists`, :func:`os.mkdir`,
    :func:`os.makedirs` and :func:`os.path.abspath`. A path whose
    segments start with the segments of the mount point is routed to
    the mock file system with the mount point stripped off; every
    other path falls back to the real file system functions captured
    intercepted at import time and logs a debug message, so that the
    accesses leaking out of the mount point stay visible in debug
    logs.

    Parameters
    ----------
    file_system : MockFileSystem
        The mock file system to route to.
    mount_point : str
        The absolute virtual path to mount the file system at, e.g.
        ``"/sincomp"`` on POSIX or ``"X:\\sincomp"`` on Windows.

    Returns
    -------
    types.SimpleNamespace
        The routing functions, named ``mock_open``, ``mock_walk``,
        ``mock_isdir``, ``mock_isfile``, ``mock_exists``,
        ``mock_mkdir``, ``mock_makedirs`` and ``mock_abspath``.

    Raises
    ------
    ValueError
        If the mount point does not hold the file system root marker
        and at least one segment.
    """

    mount_segments = MockFileSystem._segments(mount_point)
    if len(mount_segments) < 2:
        raise ValueError(
            f"invalid mount point {mount_point!r}, it must contain the "
            "file system root marker and at least one segment"
        )

    if _exists(mount_point):
        _logger.warning(
            "the mount point %r exists on the real file system, leaked "
            "file system access would silently succeed",
            mount_point,
        )

    def relative(path: str | os.PathLike) -> str | None:
        """Return the tree-relative path of a mounted path, or None.

        Arguments that are not file system paths at all, such as the
        file descriptors passed by some libraries, are reported as
        not mounted so that the real implementation handles them.
        Paths outside the mount point are reported as not mounted
        too, logging a debug message about the fallback.
        """

        try:
            path = os.fspath(path)
        except TypeError:
            return None

        segments = MockFileSystem._segments(path)
        if segments[:len(mount_segments)] != mount_segments:
            _logger.debug(
                "%r is outside the mount point %r and is handled by "
                "the real file system",
                path,
                mount_point,
            )

            return None

        return os.sep.join(segments[len(mount_segments):])

    def mock_open(
        file: str | os.PathLike,
        mode: str = "r",
        *args,
        **kwargs,
    ) -> io.IOBase:
        """Fake :func:`open` for the paths under the mount point."""

        rel = relative(file)
        if rel is None:
            return _open(file, mode, *args, **kwargs)

        return file_system.open(rel, mode, *args, **kwargs)

    def mock_walk(
        top: str | os.PathLike,
        *args,
        **kwargs,
    ) -> Iterator[tuple[str, list[str], list[str]]]:
        """Fake :func:`os.walk` for the paths under the mount point.

        The yielded paths belong to the namespace of the caller: the
        walk root is the given path, and the subdirectory paths are
        joined with it, like :func:`os.walk` does, instead of the
        tree-relative paths of the underlying file system.
        """

        rel = relative(top)
        if rel is None:
            return _walk(top, *args, **kwargs)

        root = os.fspath(top)
        base = MockFileSystem._name_segments(rel)

        def routed() -> Iterator[tuple[str, list[str], list[str]]]:
            for node, dirnames, filenames in file_system.walk(
                rel, *args, **kwargs
            ):
                # rebuild the caller-namespace paths from the tree
                # segments beyond the walk root
                parts = MockFileSystem._name_segments(node)[len(base):]
                yield os.path.join(root, *parts), dirnames, filenames

        return routed()

    def mock_isdir(path: str | os.PathLike) -> bool:
        """Fake :func:`os.path.isdir` for the mounted paths."""

        rel = relative(path)
        if rel is None:
            return _isdir(path)

        return file_system.isdir(rel)

    def mock_isfile(path: str | os.PathLike) -> bool:
        """Fake :func:`os.path.isfile` for the mounted paths."""

        rel = relative(path)
        if rel is None:
            return _isfile(path)

        return file_system.isfile(rel)

    def mock_exists(path: str | os.PathLike) -> bool:
        """Fake :func:`os.path.exists` for the mounted paths."""

        rel = relative(path)
        if rel is None:
            return _exists(path)

        return file_system.exists(rel)

    def mock_mkdir(
        path: str | os.PathLike,
        mode: int = 0o777,
        *args,
        **kwargs,
    ) -> None:
        """Fake :func:`os.mkdir` for the mounted paths."""

        rel = relative(path)
        if rel is None:
            return _mkdir(path, mode, *args, **kwargs)

        return file_system.mkdir(rel, mode, *args, **kwargs)

    def mock_makedirs(
        name: str | os.PathLike,
        mode: int = 0o777,
        exist_ok: bool = False,
    ) -> None:
        """Fake :func:`os.makedirs` for the mounted paths."""

        rel = relative(name)
        if rel is None:
            return _makedirs(name, mode, exist_ok=exist_ok)

        return file_system.makedirs(rel, mode, exist_ok=exist_ok)

    def mock_abspath(path: str | os.PathLike) -> str:
        """Fake :func:`os.path.abspath` for the mounted paths.

        The real :func:`os.path.abspath` resolves a path like
        ``"/sincomp/x"`` to the root of the current drive on Windows,
        which breaks the routing of the callers of the resolved path;
        mounted paths are returned unchanged instead.
        """

        rel = relative(path)
        if rel is None:
            return _abspath(path)

        return os.fspath(path)

    return types.SimpleNamespace(
        mock_open=mock_open,
        mock_walk=mock_walk,
        mock_isdir=mock_isdir,
        mock_isfile=mock_isfile,
        mock_exists=mock_exists,
        mock_mkdir=mock_mkdir,
        mock_makedirs=mock_makedirs,
        mock_abspath=mock_abspath,
    )
