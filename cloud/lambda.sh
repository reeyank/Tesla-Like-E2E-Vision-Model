#!/usr/bin/env bash
# Tiny Lambda Cloud helper. Usage:
#   cloud/lambda.sh status            list running instances + spend so far
#   cloud/lambda.sh launch [type] [regions...]   default: gpu_1x_a100_sxm4 in us-east-1, us-west-2
#   e.g. cloud/lambda.sh launch gpu_4x_a100 us-south-2
#   cloud/lambda.sh terminate         terminate ALL running instances (stops billing)
#   cloud/lambda.sh guard <minutes>   terminate everything after <minutes> (budget safety net)
set -euo pipefail
K=$(cat ~/.config/lambda/api_key); B=https://cloud.lambda.ai/api/v1
LEDGER="$(dirname "$0")/spend_ledger.csv"
api() { curl -s -u "$K:" "$@"; }

case "${1:-status}" in
  status)
    api $B/instances | python3 -c '
import sys,json
d=json.load(sys.stdin)["data"]
print(f"{len(d)} running")
for i in d: print(" ",i["id"],i["instance_type"]["name"],i["region"]["name"],i["status"],i.get("ip"),"$%.2f/hr" % (i["instance_type"]["price_cents_per_hour"]/100))'
    if [ -f "$LEDGER" ]; then echo "--- ledger:"; cat "$LEDGER"; fi ;;
  launch)
    KEY=$(api $B/ssh-keys | python3 -c 'import sys,json;print(json.load(sys.stdin)["data"][0]["name"])')
    TYPE=${2:-gpu_1x_a100_sxm4}; shift $(( $# > 1 ? 2 : 1 ))
    REGIONS=${*:-us-east-1 us-west-2}
    PRICE=$(api $B/instance-types | python3 -c "import sys,json;print(json.load(sys.stdin)['data']['$TYPE']['instance_type']['price_cents_per_hour']/100)")
    for R in $REGIONS; do
      out=$(api -X POST $B/instance-operations/launch -H 'Content-Type: application/json' \
        -d "{\"region_name\":\"$R\",\"instance_type_name\":\"$TYPE\",\"ssh_key_names\":[\"$KEY\"],\"quantity\":1,\"name\":\"waymo-e2e\"}")
      if echo "$out" | grep -q instance_ids; then
        echo "launched in $R: $out"; echo "$(date -u +%FT%TZ),launch,$R,$TYPE,$PRICE" >> "$LEDGER"; exit 0
      fi
      echo "$R failed: $out"
    done; exit 1 ;;
  terminate)
    IDS=$(api $B/instances | python3 -c 'import sys,json;print(json.dumps([i["id"] for i in json.load(sys.stdin)["data"]]))')
    [ "$IDS" = "[]" ] && { echo "nothing running"; exit 0; }
    api -X POST $B/instance-operations/terminate -H 'Content-Type: application/json' -d "{\"instance_ids\":$IDS}"; echo
    echo "$(date -u +%FT%TZ),terminate,,," >> "$LEDGER" ;;
  guard)
    echo "guard: will terminate all instances in ${2} min (at $(date -v+${2}M +%H:%M))"
    sleep $(( ${2} * 60 )); "$0" terminate ;;
esac
