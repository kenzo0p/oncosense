"""De-identification of CT scans before anything is cached.

1. :func:`strip_metadata`: every metadata entry of the image is removed (DICOM tags,
   including the Patient group (0010,xxxx), and any key a .mha / .nrrd header carried).
   Nothing is kept by name, so a tag missing from a list cannot slip through. Only voxels
   and geometry (origin, spacing, direction) go on. SimpleITK keeps tags when it reads a
   single DICOM file or a .mha with tags; its series reader already drops them.
2. :func:`source_identifiers` reads the identifying patient attributes of a DICOM input
   (:data:`IDENTIFYING_TAGS`), and :func:`check_no_identifiers` refuses to cache a
   scan if any of their values appears in the sidecar or the file names. The attributes
   are among those the DICOM standard says to remove: DICOM PS3.15 Security and System
   Management Profiles, Annex E (Attribute Confidentiality Profiles), Table E.1-1, Basic
   Application Level Confidentiality Profile.

Error messages name the attributes, never their values. The cache key is a hash of the
scan's path, not a DICOM value. Tests in ``tests/test_ct_deid.py``.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import SimpleITK as sitk

PATIENT_GROUP = "0010|"
IDENTIFYING_TAGS = {
    "0010|0010": "PatientName",
    "0010|0020": "PatientID",
    "0010|0030": "PatientBirthDate",
    "0010|1000": "OtherPatientIDs",
    "0010|1001": "OtherPatientNames",
    "0010|1040": "PatientAddress",
    "0010|2154": "PatientTelephoneNumbers",
    "0008|0050": "AccessionNumber",
}
# Values shorter than this are only matched as a whole JSON string or file-name part,
# not as a substring (a one- or two-character ID would match unrelated digits).
_MIN_SUBSTRING = 4


class DeidentificationError(ValueError):
    """Identifying information would have been cached."""


def strip_metadata(image: sitk.Image) -> tuple[sitk.Image, int]:
    """A copy of ``image`` without any metadata; also the number of Patient-group tags
    removed. ``image`` is not modified.

    The copy is a new image built from the voxels plus origin, spacing and direction:
    erasing keys from ``sitk.Image(image)`` would also erase them from ``image`` (the
    two share their metadata dictionary).
    """
    if image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a single-channel (scalar) image")
    out = sitk.GetImageFromArray(sitk.GetArrayFromImage(image))
    out.SetOrigin(image.GetOrigin())
    out.SetSpacing(image.GetSpacing())
    out.SetDirection(image.GetDirection())
    if out.GetMetaDataKeys():
        raise DeidentificationError("Image metadata could not be removed")
    keys = image.GetMetaDataKeys()
    return out, sum(k.lower().startswith(PATIENT_GROUP) for k in keys)


def _dicom_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".dcm")
    return [path] if path.is_file() else []


def source_identifiers(path: str | Path) -> dict[str, str]:
    """``{attribute name: value}`` of the identifying attributes in a scan's headers.

    Reads the first DICOM file of a series folder (patient attributes are the same in
    every file of a series), or the header of a single file of any format. Empty
    values are left out.
    """
    files = _dicom_files(Path(path))
    if not files:
        return {}
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(files[0]))
    try:
        reader.ReadImageInformation()
    except RuntimeError:
        return {}  # unreadable header: the scan read will fail and report it
    found = {}
    for tag, name in IDENTIFYING_TAGS.items():
        if reader.HasMetaDataKey(tag):
            value = reader.GetMetaData(tag).strip()
            if value:
                found[name] = value
    return found


def _variants(value: str) -> set[str]:
    """The value and the parts of a DICOM person name (``FAMILY^GIVEN``)."""
    parts = {value, *value.replace("=", "^").split("^")}
    return {p.strip() for p in parts if p.strip()}


def check_no_identifiers(texts: Iterable[str], identifiers: dict[str, str]) -> None:
    """Raise :class:`DeidentificationError` if a value of ``identifiers`` occurs in
    ``texts`` (the sidecar JSON, file names). The message names attributes only."""
    texts = list(texts)
    tokens = set()
    for text in texts:
        tokens.update(t for t in text.replace('"', " ").replace("/", " ").split())
    leaked = sorted(
        name
        for name, value in identifiers.items()
        for v in _variants(value)
        if (len(v) >= _MIN_SUBSTRING and any(v in t for t in texts)) or v in tokens
    )
    if leaked:
        raise DeidentificationError(
            f"Refusing to cache: the cache entry would contain {sorted(set(leaked))}"
        )
