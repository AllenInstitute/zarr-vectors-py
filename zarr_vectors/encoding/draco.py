"""Draco mesh/point cloud compression wrapper.

Encoding needs DracoPy: vertex order must be kept, because links and
per-vertex attributes are aligned with it.  Decoding also works through the
``draco_decoder`` CLI tool.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import numpy.typing as npt

from zarr_vectors.exceptions import DracoError

_HAS_DRACOPY: bool | None = None


def _check_dracopy() -> bool:
    global _HAS_DRACOPY
    if _HAS_DRACOPY is None:
        try:
            import DracoPy  # noqa: F401
            _HAS_DRACOPY = True
        except ImportError:
            _HAS_DRACOPY = False
    return _HAS_DRACOPY


def draco_backend_available() -> bool:
    """True when encoding is possible, which needs DracoPy.

    The ``draco_encoder`` CLI merges duplicate points on the way in, so it
    cannot promise to keep vertex order.
    """
    return _check_dracopy()


def _require_dracopy() -> None:
    if not _check_dracopy():
        raise DracoError(
            "Draco encoding needs DracoPy (the draco_encoder CLI cannot keep "
            "vertex order). Install with: pip install DracoPy"
        )


def draco_encode_mesh(
    positions: npt.NDArray[np.floating],
    faces: npt.NDArray[np.integer],
    *,
    quantization_bits: int = 11,
    compression_level: int = 7,
) -> bytes:
    """Encode a mesh to a Draco bitstream, keeping vertex and face order.

    Args:
        positions: ``(V, 3)`` float vertex positions.
        faces: ``(F, 3)`` int triangle face indices.
        quantization_bits: Position quantization (default 11).
        compression_level: 0–10 (default 7).

    Returns:
        Draco-compressed bytes.

    Raises:
        DracoError: If encoding fails.
    """
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.uint32)

    _require_dracopy()
    return _encode_mesh_dracopy(positions, faces, quantization_bits, compression_level)


def draco_decode_mesh(data: bytes) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Decode a Draco bitstream to mesh positions and faces.

    Returns:
        (positions, faces) — ``(V, 3)`` float32 and ``(F, 3)`` int64.

    Raises:
        DracoError: If decoding fails.
    """
    if _check_dracopy():
        return _decode_mesh_dracopy(data)
    return _decode_mesh_cli(data)


def draco_encode_point_cloud(
    positions: npt.NDArray[np.floating],
    *,
    quantization_bits: int = 11,
) -> bytes:
    """Encode point positions to a Draco bitstream.

    Args:
        positions: ``(N, 3)`` float vertex positions.
        quantization_bits: Position quantization (default 11).

    Returns:
        Draco-compressed bytes.
    """
    positions = np.ascontiguousarray(positions, dtype=np.float32)

    _require_dracopy()
    return _encode_pc_dracopy(positions, quantization_bits)


def draco_decode_cell(
    data: bytes,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Decode a mesh or point-cloud bitstream to ``(V, 3)`` positions and
    ``(F, 3)`` faces (``F`` is 0 for a point cloud)."""
    if not _check_dracopy():
        return _decode_mesh_cli(data)
    try:
        import DracoPy

        decoded = DracoPy.decode(data)
        positions = np.array(decoded.points, dtype=np.float32).reshape(-1, 3)
        faces = getattr(decoded, "faces", None)
        faces = np.array([] if faces is None else faces, dtype=np.int64)
    except Exception as e:
        raise DracoError(f"DracoPy decode failed: {e}") from e
    return positions, faces.reshape(-1, 3)


def draco_decode_point_cloud(data: bytes) -> npt.NDArray[np.float32]:
    """Decode a Draco bitstream to point cloud positions.

    Returns:
        ``(N, 3)`` float32 positions.
    """
    if _check_dracopy():
        return _decode_pc_dracopy(data)
    return _decode_pc_cli(data)


# ===================================================================
# DracoPy implementations
# ===================================================================

def _encode_mesh_dracopy(
    positions: npt.NDArray, faces: npt.NDArray,
    qbits: int, clevel: int,
) -> bytes:
    try:
        import DracoPy
        return DracoPy.encode(
            positions.flatten().tolist(),
            faces.flatten().tolist(),
            quantization_bits=qbits,
            compression_level=clevel,
            preserve_order=True,
        )
    except Exception as e:
        raise DracoError(f"DracoPy mesh encode failed: {e}") from e


def _decode_mesh_dracopy(data: bytes) -> tuple[npt.NDArray, npt.NDArray]:
    try:
        import DracoPy
        mesh = DracoPy.decode(data)
        positions = np.array(mesh.points, dtype=np.float32).reshape(-1, 3)
        faces = np.array(mesh.faces, dtype=np.int64).reshape(-1, 3)
        return positions, faces
    except Exception as e:
        raise DracoError(f"DracoPy mesh decode failed: {e}") from e


def _encode_pc_dracopy(positions: npt.NDArray, qbits: int) -> bytes:
    try:
        import DracoPy
        return DracoPy.encode(
            positions.flatten().tolist(),
            quantization_bits=qbits,
            preserve_order=True,
        )
    except Exception as e:
        raise DracoError(f"DracoPy point cloud encode failed: {e}") from e


def _decode_pc_dracopy(data: bytes) -> npt.NDArray:
    try:
        import DracoPy
        pc = DracoPy.decode(data)
        return np.array(pc.points, dtype=np.float32).reshape(-1, 3)
    except Exception as e:
        raise DracoError(f"DracoPy point cloud decode failed: {e}") from e


# ===================================================================
# CLI fallback implementations
# ===================================================================

def _decode_mesh_cli(data: bytes) -> tuple[npt.NDArray, npt.NDArray]:
    try:
        with tempfile.TemporaryDirectory() as td:
            drc_path = Path(td) / "input.drc"
            ply_path = Path(td) / "output.ply"
            drc_path.write_bytes(data)
            subprocess.run(
                ["draco_decoder", "-i", str(drc_path), "-o", str(ply_path)],
                check=True, capture_output=True,
            )
            return _read_temp_ply(ply_path)
    except FileNotFoundError:
        raise DracoError(
            "Neither DracoPy nor draco_decoder CLI found. "
            "Install with: pip install DracoPy"
        )
    except subprocess.CalledProcessError as e:
        raise DracoError(f"draco_decoder failed: {e.stderr.decode()}") from e


def _decode_pc_cli(data: bytes) -> npt.NDArray:
    positions, _ = _decode_mesh_cli(data)
    return positions


def _read_temp_ply(path: Path) -> tuple[npt.NDArray, npt.NDArray]:
    """Read a minimal PLY (from Draco CLI output)."""
    with open(path, "rb") as f:
        # Parse header
        n_verts = 0
        n_faces = 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n_verts = int(line.split()[-1])
            elif line.startswith("element face"):
                n_faces = int(line.split()[-1])
            elif line == "end_header":
                break

        positions = np.frombuffer(f.read(n_verts * 12), dtype=np.float32).reshape(-1, 3)

        faces_list: list[list[int]] = []
        for _ in range(n_faces):
            count = np.frombuffer(f.read(1), dtype=np.uint8)[0]
            face = np.frombuffer(f.read(count * 4), dtype=np.int32)
            faces_list.append(face.tolist())

    faces = np.array(faces_list, dtype=np.int64) if faces_list else np.zeros((0, 3), dtype=np.int64)
    return positions.copy(), faces
