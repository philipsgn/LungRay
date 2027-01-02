"""Isolated object storage sinks for raw staging, clean DICOMs, and quarantine manifests."""

from __future__ import annotations

import importlib
import io
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, Protocol

StorageZone = Literal["raw", "clean", "quarantine"]
DEFAULT_MAX_OBJECT_BYTES = 50 * 1024 * 1024

_VALID_ZONES: frozenset[str] = frozenset({"raw", "clean", "quarantine"})
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TRUE_STRINGS = frozenset({"1", "true", "yes"})
_FALSE_STRINGS = frozenset({"0", "false", "no"})


class StorageWriteError(RuntimeError):
    """Raised when reading, writing, or deleting object storage fails (credential-free)."""


def validate_object_key(object_key: str) -> str:
    """Reject empty, traversal, slash, backslash, or whitespace object keys."""
    if not _SAFE_KEY_RE.fullmatch(object_key) or ".." in object_key:
        raise ValueError("Invalid storage object key")
    return object_key


def _validate_zone(zone: StorageZone) -> StorageZone:
    if zone not in _VALID_ZONES:
        raise ValueError(f"Invalid storage zone: {zone}")
    return zone


class StorageSink(Protocol):
    """Protocol separating raw, clean, and quarantine storage zones."""

    def put_object(
        self,
        zone: StorageZone,
        object_key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str: ...

    def get_object(
        self,
        zone: StorageZone,
        object_key: str,
        *,
        max_bytes: int = DEFAULT_MAX_OBJECT_BYTES,
    ) -> bytes: ...

    def delete_object(self, zone: StorageZone, object_key: str) -> None: ...


class LocalStorageSink:
    """Filesystem storage sink enforcing strictly isolated raw/clean/quarantine directories."""

    def __init__(self, root_dir: Path | str) -> None:
        self._root = Path(root_dir).resolve()

    def _resolve_path(self, zone: StorageZone, object_key: str) -> Path:
        safe_zone = _validate_zone(zone)
        safe_key = validate_object_key(object_key)
        raw_zone_dir = self._root / safe_zone
        if raw_zone_dir.is_symlink():
            raise ValueError("Storage zone directory must not be a symlink")
        zone_dir = raw_zone_dir.resolve()
        if zone_dir.parent != self._root:
            raise ValueError("Storage zone escapes storage root")
        raw_target = zone_dir / safe_key
        if raw_target.is_symlink():
            raise ValueError("Storage object must not be a symlink")
        target = raw_target.resolve()
        if target.parent != zone_dir:
            raise ValueError("Storage path escapes zone directory")
        return target

    def put_object(
        self,
        zone: StorageZone,
        object_key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        del content_type
        target = self._resolve_path(zone, object_key)
        tmp_path: Path | None = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(data)
            os.replace(tmp_path, target)
        except OSError:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise StorageWriteError("Local object storage write failed") from None
        return f"{zone}/{object_key}"

    def get_object(
        self,
        zone: StorageZone,
        object_key: str,
        *,
        max_bytes: int = DEFAULT_MAX_OBJECT_BYTES,
    ) -> bytes:
        target = self._resolve_path(zone, object_key)
        limit = max(1, max_bytes)
        try:
            with target.open("rb") as fh:
                data = fh.read(limit + 1)
        except OSError:
            raise StorageWriteError("Local object storage read failed") from None
        if len(data) > limit:
            raise StorageWriteError("Local object exceeds maximum allowed size")
        return data

    def delete_object(self, zone: StorageZone, object_key: str) -> None:
        target = self._resolve_path(zone, object_key)
        try:
            target.unlink(missing_ok=True)
        except OSError:
            raise StorageWriteError("Local object storage delete failed") from None


class MinioStorageSink:
    """MinIO/S3 sink storing raw, clean, and quarantine objects in separate private buckets."""

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        *,
        secure: bool = True,
        bucket_prefix: str = "meddeid",
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        clean_ep = endpoint.strip()
        clean_ak = access_key.strip()
        clean_sk = secret_key.strip()
        clean_prefix = bucket_prefix.strip().lower()
        if not clean_ep or not clean_ak or not clean_sk:
            raise ValueError("MinIO endpoint, access key, and secret key are required")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,40}", clean_prefix):
            raise ValueError("Invalid MinIO bucket prefix")
        self._endpoint = clean_ep
        self._access_key = clean_ak
        self._secret_key = clean_sk
        self._secure = secure
        self._bucket_prefix = clean_prefix
        self._client_factory = client_factory
        self._client: Any | None = None
        self._ensured_buckets: set[str] = set()

    def _bucket_name(self, zone: StorageZone) -> str:
        return f"{self._bucket_prefix}-{_validate_zone(zone)}"

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            self._client = self._client_factory(
                self._endpoint,
                access_key=self._access_key,
                secret_key=self._secret_key,
                secure=self._secure,
            )
            return self._client
        minio_mod = importlib.import_module("minio")
        self._client = minio_mod.Minio(
            self._endpoint,
            access_key=self._access_key,
            secret_key=self._secret_key,
            secure=self._secure,
        )
        return self._client

    def _ensure_bucket(self, client: Any, bucket: str) -> None:
        if bucket in self._ensured_buckets:
            return
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
        self._ensured_buckets.add(bucket)

    def put_object(
        self,
        zone: StorageZone,
        object_key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        bucket = self._bucket_name(zone)
        safe_key = validate_object_key(object_key)
        try:
            client = self._get_client()
            self._ensure_bucket(client, bucket)
            client.put_object(
                bucket,
                safe_key,
                io.BytesIO(data),
                length=len(data),
                content_type=content_type,
            )
        except Exception:
            raise StorageWriteError("Object storage write failed") from None
        return f"{zone}/{safe_key}"

    def get_object(
        self,
        zone: StorageZone,
        object_key: str,
        *,
        max_bytes: int = DEFAULT_MAX_OBJECT_BYTES,
    ) -> bytes:
        bucket = self._bucket_name(zone)
        safe_key = validate_object_key(object_key)
        limit = max(1, max_bytes)
        resp: Any | None = None
        try:
            client = self._get_client()
            resp = client.get_object(bucket, safe_key)
            data = bytes(resp.read(limit + 1))
        except Exception:
            raise StorageWriteError("Object storage read failed") from None
        finally:
            if resp is not None:
                try:
                    resp.close()
                    resp.release_conn()
                except Exception:
                    pass
        if len(data) > limit:
            raise StorageWriteError("Object exceeds maximum allowed size")
        return data

    def delete_object(self, zone: StorageZone, object_key: str) -> None:
        bucket = self._bucket_name(zone)
        safe_key = validate_object_key(object_key)
        try:
            client = self._get_client()
            client.remove_object(bucket, safe_key)
        except Exception:
            raise StorageWriteError("Object storage delete failed") from None


def build_storage_sink_from_env(
    fallback_root: Path | str,
    env: Mapping[str, str] | None = None,
) -> StorageSink:
    """Return MinioStorageSink when MEDDEID_MINIO_ENDPOINT is set, else LocalStorageSink."""
    mapping = env if env is not None else os.environ
    endpoint = mapping.get("MEDDEID_MINIO_ENDPOINT", "").strip()
    if endpoint:
        access_key = mapping.get("MEDDEID_MINIO_ACCESS_KEY", "").strip()
        secret_key = mapping.get("MEDDEID_MINIO_SECRET_KEY", "").strip()
        raw_secure = mapping.get("MEDDEID_MINIO_SECURE", "").strip().lower()
        if not raw_secure or raw_secure in _TRUE_STRINGS:
            secure = True
        elif raw_secure in _FALSE_STRINGS:
            secure = False
        else:
            raise ValueError("MEDDEID_MINIO_SECURE must be a boolean")
        prefix = mapping.get("MEDDEID_MINIO_BUCKET_PREFIX", "meddeid").strip() or "meddeid"
        return MinioStorageSink(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
            bucket_prefix=prefix,
        )
    return LocalStorageSink(fallback_root)
