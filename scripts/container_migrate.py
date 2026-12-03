"""Idempotent Compose migration and least-privilege application grants."""

import os

import psycopg
from alembic import command
from alembic.config import Config
from psycopg import sql
from sqlalchemy.engine import make_url


def _admin_connection():
    parsed = make_url(os.environ["DATABASE_URL"])
    if parsed.drivername != "postgresql+psycopg":
        raise ValueError("Migration database URL must use postgresql+psycopg")
    return psycopg.connect(
        host=parsed.host,
        port=parsed.port or 5432,
        dbname=parsed.database,
        user=parsed.username,
        password=parsed.password,
        autocommit=True,
    )


def main() -> None:
    app_user = os.environ.get("DB_APP_USER", "retention_app")
    app_password = os.environ["DB_APP_PASSWORD"]
    if not app_user.isidentifier() or not app_password:
        raise ValueError("Application database role configuration is invalid")
    with _admin_connection() as connection:
        exists = connection.execute(
            "SELECT 1 FROM pg_roles WHERE rolname = %s", (app_user,)
        ).fetchone()
        if exists is None:
            connection.execute(
                sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                    sql.Identifier(app_user), sql.Literal(app_password)
                ),
            )
        else:
            connection.execute(
                sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {}").format(
                    sql.Identifier(app_user), sql.Literal(app_password)
                ),
            )
    command.upgrade(Config("alembic.ini"), "head")
    with _admin_connection() as connection:
        role = sql.Identifier(app_user)
        connection.execute(
            sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
                sql.Identifier(os.environ.get("DB_NAME", "retention_app")), role
            )
        )
        connection.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role))
        connection.execute(
            sql.SQL(
                "GRANT SELECT, INSERT, UPDATE ON TABLE "
                "public.customers, public.predictions, "
                "public.explanations, public.recommendations TO {}"
            ).format(role)
        )
        connection.execute(
            sql.SQL(
                "GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {}"
            ).format(role)
        )
    print("Database migration and application grants complete")


if __name__ == "__main__":
    main()
