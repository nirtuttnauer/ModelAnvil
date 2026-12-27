#!/bin/sh
# Gives a database made by an earlier version, which used an example password from the source code, this
# installation's own password. The data stays as it is. A new database already has the right password.
set -eu
password=$(cat /secrets/postgres_password)

if PGPASSWORD="$password" psql -h db -U modelanvil -d modelanvil -qAtc 'SELECT 1' >/dev/null 2>&1; then
  exit 0
fi
if printf "ALTER ROLE modelanvil PASSWORD :'new';" |
   PGPASSWORD=local-dev-only psql -h db -U modelanvil -d modelanvil -v ON_ERROR_STOP=1 -v "new=$password" -q >/dev/null 2>&1; then
  echo "The database now uses this installation's own password instead of the example one."
  exit 0
fi
echo "The database has a password this installation doesn't know. Set POSTGRES_PASSWORD in .env to the one it was created with, then start again." >&2
exit 1
