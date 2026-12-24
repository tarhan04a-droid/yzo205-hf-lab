#!/bin/sh
set -eu
cd "$(dirname "$0")"
metadata_token=$(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)
ip=$(curl -fsS -H "X-aws-ec2-metadata-token: $metadata_token" http://169.254.169.254/latest/meta-data/public-ipv4)
cert_name="allomaze-$ip"
docker run --rm -v allomaze-acme:/var/www/acme -v /etc/letsencrypt:/etc/letsencrypt certbot/certbot:v5.4.0 certonly --preferred-profile shortlived --webroot -w /var/www/acme --ip-address "$ip" --cert-name "$cert_name" --non-interactive --agree-tos --register-unsafely-without-email --keep-until-expiring
install -d -m 700 /var/lib/allomaze/tls
changed=0
if ! cmp -s "/etc/letsencrypt/live/$cert_name/fullchain.pem" /var/lib/allomaze/tls/fullchain.pem; then
    install -m 644 "/etc/letsencrypt/live/$cert_name/fullchain.pem" /var/lib/allomaze/tls/fullchain.pem
    install -m 600 "/etc/letsencrypt/live/$cert_name/privkey.pem" /var/lib/allomaze/tls/privkey.pem
    changed=1
fi
docker compose -f compose.yaml -f compose.https.yaml up -d --no-deps --no-build apache
if [ "$changed" = 1 ]; then
    docker compose -f compose.yaml -f compose.https.yaml exec -T apache httpd -t
    docker compose -f compose.yaml -f compose.https.yaml exec -T apache httpd -k graceful
fi
