#!/bin/sh
# Runs once before the other services of compose.yaml start. It makes this installation's own secrets in the
# `secrets` volume on first start and keeps them after that. A value set in .env or the environment is used instead.
set -eu
cd /secrets
umask 077

keep() { # file name, value from the environment
  if [ -n "$2" ]; then
    printf '%s' "$2" > "$1.new" && mv "$1.new" "$1"
  elif [ ! -s "$1" ]; then
    head -c 48 /dev/urandom | base64 | tr -d '\n' | tr '+/' '-_' > "$1.new" && mv "$1.new" "$1"
    echo "Made this installation's own $1."
  fi
}

keep django_secret_key "${DJANGO_SECRET_KEY:-}"
keep postgres_password "${POSTGRES_PASSWORD:-}"
keep s3_secret_key "${S3_SECRET_KEY:-}"
keep rabbitmq_password ""
printf 'amqp://modelanvil:%s@rabbitmq:5672/%%2F' "$(cat rabbitmq_password)" > rabbitmq_url
# PostgreSQL reads its password file as its own user, not as root.
chmod 0444 postgres_password
