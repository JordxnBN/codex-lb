from __future__ import annotations

import argparse
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from cryptography.fernet import InvalidToken

from app.core.crypto import TokenEncryptor
from app.db.sqlite_utils import check_sqlite_integrity, sqlite_db_path_from_url

logger = logging.getLogger(__name__)

_DUPLICATE_ACCOUNT_SUFFIX = "__copy"


@dataclass(slots=True)
class AccountRow:
    id: str
    chatgpt_account_id: str | None
    email: str
    plan_type: str
    access_token_encrypted: bytes
    refresh_token_encrypted: bytes
    id_token_encrypted: bytes
    last_refresh: str
    created_at: str | None
    status: str
    deactivation_reason: str | None
    reset_at: int | None


@dataclass(slots=True)
class MergeOutcome:
    scanned: int
    inserted: int
    updated: int
    skipped: int


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge account rows from one sqlite DB into another.")
    parser.add_argument("--source-db", required=True, help="Path to source sqlite DB")
    parser.add_argument("--source-key-file", help="Source encryption key file path")
    parser.add_argument("--target-db", help="Path to target sqlite DB (default: settings.database_url)")
    parser.add_argument("--target-key-file", help="Target encryption key file path")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip accounts when target already has same email (default is update by email)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show what would change without writing")
    return parser.parse_args(args=argv)


def _resolve_target_db(target_db: str | None) -> Path:
    if target_db:
        return Path(target_db).expanduser()

    from app.core.config.settings import get_settings

    settings = get_settings()
    resolved = sqlite_db_path_from_url(settings.database_url)
    if resolved is None:
        raise RuntimeError("database_url is not a sqlite file path")
    return resolved


def _resolve_source_key(source_db: Path, source_key_file: str | None) -> Path:
    if source_key_file:
        return Path(source_key_file).expanduser()
    return source_db.with_name("encryption.key")


def _resolve_target_key(target_key_file: str | None) -> Path:
    if target_key_file:
        return Path(target_key_file).expanduser()

    from app.core.config.settings import get_settings

    return get_settings().encryption_key_file


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    return connection


def _as_bytes(value: object, *, field_name: str, account_id: str) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, memoryview):
        return value.tobytes()
    raise TypeError(f"{field_name} is not bytes for account_id={account_id!r}")


def _as_optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    raise TypeError(f"reset_at is not an int-compatible value: {value!r}")


def _row_to_account(row: sqlite3.Row) -> AccountRow:
    account_id_value = row["id"]
    if not isinstance(account_id_value, str):
        raise TypeError(f"account id must be a string, got {type(account_id_value)!r}")

    email_value = row["email"]
    if not isinstance(email_value, str):
        raise TypeError(f"email must be a string for account_id={account_id_value!r}")

    plan_value = row["plan_type"]
    if not isinstance(plan_value, str):
        raise TypeError(f"plan_type must be a string for account_id={account_id_value!r}")

    last_refresh_value = row["last_refresh"]
    if not isinstance(last_refresh_value, str):
        raise TypeError(f"last_refresh must be a string for account_id={account_id_value!r}")

    status_value = row["status"]
    if not isinstance(status_value, str):
        raise TypeError(f"status must be a string for account_id={account_id_value!r}")

    chatgpt_account_id_value = row["chatgpt_account_id"]
    if chatgpt_account_id_value is not None and not isinstance(chatgpt_account_id_value, str):
        raise TypeError(f"chatgpt_account_id must be a string or null for account_id={account_id_value!r}")

    created_at_value = row["created_at"]
    if created_at_value is not None and not isinstance(created_at_value, str):
        raise TypeError(f"created_at must be a string or null for account_id={account_id_value!r}")

    deactivation_reason_value = row["deactivation_reason"]
    if deactivation_reason_value is not None and not isinstance(deactivation_reason_value, str):
        raise TypeError(f"deactivation_reason must be a string or null for account_id={account_id_value!r}")

    return AccountRow(
        id=account_id_value,
        chatgpt_account_id=chatgpt_account_id_value,
        email=email_value,
        plan_type=plan_value,
        access_token_encrypted=_as_bytes(
            row["access_token_encrypted"],
            field_name="access_token_encrypted",
            account_id=account_id_value,
        ),
        refresh_token_encrypted=_as_bytes(
            row["refresh_token_encrypted"],
            field_name="refresh_token_encrypted",
            account_id=account_id_value,
        ),
        id_token_encrypted=_as_bytes(
            row["id_token_encrypted"],
            field_name="id_token_encrypted",
            account_id=account_id_value,
        ),
        last_refresh=last_refresh_value,
        created_at=created_at_value,
        status=status_value,
        deactivation_reason=deactivation_reason_value,
        reset_at=_as_optional_int(row["reset_at"]),
    )


def _fetch_source_accounts(conn: sqlite3.Connection) -> list[AccountRow]:
    rows = conn.execute(
        """
        SELECT
            id,
            chatgpt_account_id,
            email,
            plan_type,
            access_token_encrypted,
            refresh_token_encrypted,
            id_token_encrypted,
            last_refresh,
            created_at,
            status,
            deactivation_reason,
            reset_at
        FROM accounts
        ORDER BY email ASC, id ASC
        """
    ).fetchall()
    return [_row_to_account(row) for row in rows]


def _account_exists(conn: sqlite3.Connection, account_id: str) -> bool:
    row = conn.execute("SELECT id FROM accounts WHERE id = ? LIMIT 1", (account_id,)).fetchone()
    return row is not None


def _next_available_account_id(conn: sqlite3.Connection, base_id: str) -> str:
    candidate = base_id
    sequence = 2
    while _account_exists(conn, candidate):
        candidate = f"{base_id}{_DUPLICATE_ACCOUNT_SUFFIX}{sequence}"
        sequence += 1
    return candidate


def _existing_id_by_email(conn: sqlite3.Connection, email: str) -> str | None:
    row = conn.execute("SELECT id FROM accounts WHERE email = ? ORDER BY created_at ASC, id ASC LIMIT 1", (email,)).fetchone()
    if row is None:
        return None
    value = row["id"]
    if not isinstance(value, str):
        raise TypeError(f"target account id must be a string for email={email!r}")
    return value


def _decode_or_raise(encryptor: TokenEncryptor, value: bytes, *, account_id: str, field_name: str) -> str:
    try:
        return encryptor.decrypt(value)
    except InvalidToken as exc:
        raise RuntimeError(
            f"Cannot decrypt {field_name} for account_id={account_id!r}. "
            "Check --source-key-file and ensure it matches the source DB."
        ) from exc


def _re_encrypt_tokens(row: AccountRow, source_encryptor: TokenEncryptor, target_encryptor: TokenEncryptor) -> AccountRow:
    access = _decode_or_raise(
        source_encryptor,
        row.access_token_encrypted,
        account_id=row.id,
        field_name="access_token_encrypted",
    )
    refresh = _decode_or_raise(
        source_encryptor,
        row.refresh_token_encrypted,
        account_id=row.id,
        field_name="refresh_token_encrypted",
    )
    id_token = _decode_or_raise(
        source_encryptor,
        row.id_token_encrypted,
        account_id=row.id,
        field_name="id_token_encrypted",
    )

    return AccountRow(
        id=row.id,
        chatgpt_account_id=row.chatgpt_account_id,
        email=row.email,
        plan_type=row.plan_type,
        access_token_encrypted=target_encryptor.encrypt(access),
        refresh_token_encrypted=target_encryptor.encrypt(refresh),
        id_token_encrypted=target_encryptor.encrypt(id_token),
        last_refresh=row.last_refresh,
        created_at=row.created_at,
        status=row.status,
        deactivation_reason=row.deactivation_reason,
        reset_at=row.reset_at,
    )


def merge_accounts(
    *,
    source_db: Path,
    source_key_file: Path,
    target_db: Path,
    target_key_file: Path,
    skip_existing: bool,
    dry_run: bool,
) -> MergeOutcome:
    if not source_db.exists():
        raise FileNotFoundError(f"source db not found: {source_db}")
    if not target_db.exists():
        raise FileNotFoundError(f"target db not found: {target_db}")
    if not source_key_file.exists():
        raise FileNotFoundError(f"source key file not found: {source_key_file}")

    source_integrity = check_sqlite_integrity(source_db)
    if not source_integrity.ok:
        details = source_integrity.details or "unknown error"
        raise RuntimeError(f"source db integrity check failed: {details}")

    target_integrity = check_sqlite_integrity(target_db)
    if not target_integrity.ok:
        details = target_integrity.details or "unknown error"
        raise RuntimeError(f"target db integrity check failed: {details}")

    source_encryptor = TokenEncryptor(key_file=source_key_file)
    target_encryptor = TokenEncryptor(key_file=target_key_file)

    with _connect(source_db) as source_conn, _connect(target_db) as target_conn:
        source_rows = _fetch_source_accounts(source_conn)

        if dry_run:
            inserted = 0
            updated = 0
            skipped = 0
            for row in source_rows:
                existing_id = _existing_id_by_email(target_conn, row.email)
                if existing_id is not None:
                    if skip_existing:
                        skipped += 1
                    else:
                        updated += 1
                    continue
                inserted += 1
            return MergeOutcome(scanned=len(source_rows), inserted=inserted, updated=updated, skipped=skipped)

        target_conn.execute("BEGIN IMMEDIATE")

        inserted = 0
        updated = 0
        skipped = 0

        for source_row in source_rows:
            migrated = _re_encrypt_tokens(source_row, source_encryptor, target_encryptor)
            existing_id = _existing_id_by_email(target_conn, migrated.email)

            if existing_id is not None:
                if skip_existing:
                    skipped += 1
                    continue
                target_conn.execute(
                    """
                    UPDATE accounts
                    SET
                        chatgpt_account_id = ?,
                        email = ?,
                        plan_type = ?,
                        access_token_encrypted = ?,
                        refresh_token_encrypted = ?,
                        id_token_encrypted = ?,
                        last_refresh = ?,
                        status = ?,
                        deactivation_reason = ?,
                        reset_at = ?
                    WHERE id = ?
                    """,
                    (
                        migrated.chatgpt_account_id,
                        migrated.email,
                        migrated.plan_type,
                        migrated.access_token_encrypted,
                        migrated.refresh_token_encrypted,
                        migrated.id_token_encrypted,
                        migrated.last_refresh,
                        migrated.status,
                        migrated.deactivation_reason,
                        migrated.reset_at,
                        existing_id,
                    ),
                )
                updated += 1
                continue

            insert_id = _next_available_account_id(target_conn, migrated.id)
            created_at = migrated.created_at or _timestamp()
            target_conn.execute(
                """
                INSERT INTO accounts (
                    id,
                    chatgpt_account_id,
                    email,
                    plan_type,
                    access_token_encrypted,
                    refresh_token_encrypted,
                    id_token_encrypted,
                    last_refresh,
                    created_at,
                    status,
                    deactivation_reason,
                    reset_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    insert_id,
                    migrated.chatgpt_account_id,
                    migrated.email,
                    migrated.plan_type,
                    migrated.access_token_encrypted,
                    migrated.refresh_token_encrypted,
                    migrated.id_token_encrypted,
                    migrated.last_refresh,
                    created_at,
                    migrated.status,
                    migrated.deactivation_reason,
                    migrated.reset_at,
                ),
            )
            inserted += 1

        target_conn.commit()

    return MergeOutcome(scanned=len(source_rows), inserted=inserted, updated=updated, skipped=skipped)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    source_db = Path(args.source_db).expanduser()
    source_key_file = _resolve_source_key(source_db, args.source_key_file)
    target_db = _resolve_target_db(args.target_db)
    target_key_file = _resolve_target_key(args.target_key_file)

    outcome = merge_accounts(
        source_db=source_db,
        source_key_file=source_key_file,
        target_db=target_db,
        target_key_file=target_key_file,
        skip_existing=bool(args.skip_existing),
        dry_run=bool(args.dry_run),
    )

    logger.info(
        "accounts merge complete scanned=%s inserted=%s updated=%s skipped=%s dry_run=%s",
        outcome.scanned,
        outcome.inserted,
        outcome.updated,
        outcome.skipped,
        bool(args.dry_run),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
