"""Stage 1: recursive whitelist-only DICOM metadata filter and marker injection."""

from __future__ import annotations

import copy

from pydantic import BaseModel, ConfigDict, Field
from pydicom.datadict import tag_for_keyword
from pydicom.dataset import Dataset
from pydicom.tag import BaseTag, Tag

from meddeid_vn.config import ProfileConfig
from meddeid_vn.models import QuarantineReason

PIXEL_DATA_TAGS = frozenset(
    {
        Tag(0x7FE0, 0x0010),  # PixelData
        Tag(0x7FE0, 0x0008),  # FloatPixelData
        Tag(0x7FE0, 0x0009),  # DoubleFloatPixelData
    }
)
ICON_IMAGE_TAG = Tag(0x0088, 0x0200)
PATIENT_IDENTITY_REMOVED_TAG = Tag(0x0012, 0x0062)
DEIDENTIFICATION_METHOD_TAG = Tag(0x0012, 0x0063)

FREE_TEXT_KEYWORDS = frozenset(
    {
        "StudyDescription",
        "SeriesDescription",
        "ImageComments",
        "ProtocolName",
        "InstitutionName",
        "InstitutionAddress",
        "ReferringPhysicianName",
        "PerformingPhysicianName",
        "OperatorsName",
        "PhysiciansOfRecord",
        "RequestingPhysician",
        "PatientComments",
        "AdditionalPatientHistory",
        "AdmittingDiagnosesDescription",
        "RequestedProcedureDescription",
        "PerformedProcedureStepDescription",
    }
)

FILE_META_ALLOWED_KEYWORDS = frozenset(
    {
        "FileMetaInformationGroupLength",
        "FileMetaInformationVersion",
        "MediaStorageSOPClassUID",
        "MediaStorageSOPInstanceUID",
        "TransferSyntaxUID",
        "ImplementationClassUID",
        "ImplementationVersionName",
    }
)


class MetadataReport(BaseModel):
    """PHI-free summary counts of Stage 1 metadata filtering actions."""

    model_config = ConfigDict(extra="forbid")

    dropped_private: int = 0
    dropped_overlay: int = 0
    dropped_curve: int = 0
    dropped_icon: int = 0
    dropped_free_text: int = 0
    dropped_unlisted: int = 0
    file_meta_scrubbed: int = 0
    quarantine_reasons: list[QuarantineReason] = Field(default_factory=list)


def _resolve_tag(name: str) -> BaseTag:
    tag_int = tag_for_keyword(name)
    if tag_int is None:
        raise ValueError(f"Unknown DICOM tag keyword in profile: {name}")
    return Tag(tag_int)


def _classify_and_count_drop(tag: BaseTag, keyword: str, report: MetadataReport) -> None:
    if tag.is_private:
        report.dropped_private += 1
    elif 0x6000 <= tag.group <= 0x60FF:
        report.dropped_overlay += 1
    elif 0x5000 <= tag.group <= 0x50FF:
        report.dropped_curve += 1
    elif tag == ICON_IMAGE_TAG:
        report.dropped_icon += 1
    elif keyword in FREE_TEXT_KEYWORDS:
        report.dropped_free_text += 1
    else:
        report.dropped_unlisted += 1


def _filter_dataset(
    ds: Dataset,
    allowed_tags: frozenset[BaseTag],
    review_tags: frozenset[BaseTag],
    quarantine_on_review: bool,
    recurse_sequences: bool,
    report: MetadataReport,
) -> None:
    for elem in list(ds):
        tag = elem.tag
        keyword = elem.keyword

        if tag in PIXEL_DATA_TAGS:
            continue

        if tag in review_tags:
            if quarantine_on_review and QuarantineReason.UNKNOWN_TAG_REVIEW not in (
                report.quarantine_reasons
            ):
                report.quarantine_reasons.append(QuarantineReason.UNKNOWN_TAG_REVIEW)
            _classify_and_count_drop(tag, keyword, report)
            del ds[tag]
            continue

        if tag.is_private or 0x6000 <= tag.group <= 0x60FF or 0x5000 <= tag.group <= 0x50FF:
            _classify_and_count_drop(tag, keyword, report)
            del ds[tag]
            continue

        if tag == ICON_IMAGE_TAG or tag not in allowed_tags:
            _classify_and_count_drop(tag, keyword, report)
            del ds[tag]
            continue

        if elem.VR == "SQ" and recurse_sequences:
            for item in elem.value:
                _filter_dataset(
                    item,
                    allowed_tags,
                    review_tags,
                    quarantine_on_review,
                    recurse_sequences,
                    report,
                )


def _scrub_file_meta(ds: Dataset, allowed_meta_tags: frozenset[BaseTag]) -> int:
    file_meta = getattr(ds, "file_meta", None)
    if not file_meta:
        return 0
    scrubbed = 0
    for elem in list(file_meta):
        if elem.tag not in allowed_meta_tags:
            del file_meta[elem.tag]
            scrubbed += 1
    return scrubbed


def filter_metadata(ds: Dataset, profile: ProfileConfig) -> tuple[Dataset, MetadataReport]:
    """Return a deep-copied dataset filtered strictly by profile whitelist + markers."""
    allowed_tags = frozenset(_resolve_tag(name) for name in profile.allowed_tags)
    review_tags = frozenset(_resolve_tag(name) for name in profile.review_required_tags)
    allowed_meta_tags = frozenset(_resolve_tag(name) for name in FILE_META_ALLOWED_KEYWORDS)

    out = copy.deepcopy(ds)
    report = MetadataReport()

    _filter_dataset(
        out,
        allowed_tags,
        review_tags,
        profile.quarantine.quarantine_on_unknown_review_tag,
        profile.drop_classes.recurse_sequences,
        report,
    )
    report.file_meta_scrubbed = _scrub_file_meta(out, allowed_meta_tags)

    out.add_new(
        PATIENT_IDENTITY_REMOVED_TAG,
        "CS",
        profile.deidentification_markers.patient_identity_removed,
    )
    out.add_new(
        DEIDENTIFICATION_METHOD_TAG,
        "LO",
        profile.deidentification_markers.deidentification_method,
    )
    return out, report
