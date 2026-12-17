#!/usr/bin/env bash
set -euo pipefail

target=${1:?Usage: bash scripts/migrate_database.sh ci\|development\|production}
case "$target" in
    ci|development|production) ;;
    *) echo "Unknown migration target: $target" >&2; exit 2 ;;
esac

: "${FLYWAY_URL:?Set FLYWAY_URL for the migration role}"
: "${FLYWAY_USER:?Set FLYWAY_USER for the migration role}"
: "${FLYWAY_PASSWORD:?Set FLYWAY_PASSWORD for the migration role}"

relation=${RESTAURANT_RELATION:-public.restaurants}
if [[ ! $relation =~ ^[a-zA-Z_][a-zA-Z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_]*$ ]]; then
    echo 'RESTAURANT_RELATION must contain a schema and table or view name, separated by a dot.' >&2
    exit 2
fi

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mounts=(--volume "$repo_root/db/migrations:/flyway/sql:ro")
if [[ -n ${DB_CA_CERT:-} ]]; then
    mount_dir=$(mktemp -d)
    trap 'rm -f "$mount_dir/ca.crt"; rmdir "$mount_dir"' EXIT
    printf '%s\n' "$DB_CA_CERT" > "$mount_dir/ca.crt"
    mounts+=(--volume "$mount_dir/ca.crt:/flyway/ca.crt:ro")
fi

flyway() {
    docker run --rm --network host "${mounts[@]}" \
        --env FLYWAY_URL --env FLYWAY_USER --env FLYWAY_PASSWORD \
        flyway/flyway:13.15.0 \
        -locations=filesystem:/flyway/sql -table=klean_schema_history -defaultSchema=public \
        -baselineOnMigrate=false -cleanDisabled=true -validateMigrationNaming=true \
        "-placeholders.restaurantSchema=${relation%.*}" \
        "-placeholders.restaurantTable=${relation#*.}" "$@"
}

if [[ $target == production ]]; then
    if ! flyway -outputType=json info | jq -e '.schemaVersion != null and .schemaVersion != ""' >/dev/null; then
        echo 'Production has no readable Flyway version. Verify the target and initialize its Flyway history before deploying.' >&2
        exit 1
    fi
fi

flyway migrate
flyway validate
