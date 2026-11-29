#!/bin/sh
# Install the public qjs-ort playground on this host: the runit service and the nginx vhost.
#
#   sudo sh deploy/install.sh service     user "ortplay", /var/lib/ort-playground, runit service (starts at once)
#   sudo sh deploy/install.sh stub        nginx vhost with only the port 80 server (for the acme challenge)
#   ... then, as your own user, issue the certificate (the command is printed by "stub")
#   sudo sh deploy/install.sh full        nginx vhost with https and the WebSocket proxy
#   sh deploy/install.sh status           what is in place, changes nothing
#
# The code is the cmake install of this project (/usr/local/share/qjs-ort, bin/ort-playground):
#   cmake --install build/x86_64-linux-debug      (as root, once per change)
# Nothing here touches the other vhosts or services. Every step is safe to run again.
set -eu

host=ort.transistorisiert.ch
here=$(cd "$(dirname "$0")" && pwd)
sv_dir=/var/service/ort-playground
vhost=/etc/nginx/sites-available/$host
enabled=/etc/nginx/sites-enabled/$host
data=/var/lib/ort-playground

need_root() { [ "$(id -u)" = 0 ] || { echo "install.sh: $1 needs root: sudo sh $0 $1" >&2; exit 1; }; }

case ${1:-} in
  service)
    need_root service
    [ -x /usr/local/bin/ort-playground ] || { echo "install.sh: /usr/local/bin/ort-playground is missing, run cmake --install first" >&2; exit 1; }
    id ortplay >/dev/null 2>&1 || useradd --system --home-dir "$data" --shell /usr/sbin/nologin ortplay
    mkdir -p "$data/models" "$data/tmp"
    chown -R ortplay: "$data"
    chmod 700 "$data"
    mkdir -p "$sv_dir/log/main"
    # svlogd runs as the user "log" (see log/run) and must be able to write here
    chown log: "$sv_dir/log/main"
    cp "$here/runit/ort-playground/run" "$sv_dir/run"
    cp "$here/runit/ort-playground/log/run" "$sv_dir/log/run"
    chmod 755 "$sv_dir/run" "$sv_dir/log/run"
    [ -e /etc/service/ort-playground ] || ln -s "$sv_dir" /etc/service/ort-playground
    echo "service installed; the first start downloads the models (about 25 MB), watch: tail -f $sv_dir/log/main/current"
    ;;
  stub)
    need_root stub
    sed '/^#HTTPS-BEGIN/,/^#HTTPS-END/d' "$here/nginx/$host.conf" > "$vhost"
    [ -e "$enabled" ] || ln -s "$vhost" "$enabled"
    nginx -t && nginx -s reload
    echo "port 80 is up for $host. Now issue the certificate as your own user:"
    echo "  ~/.acme.sh/acme.sh --issue -d $host -w /var/www/html"
    echo "then: sudo sh $0 full"
    ;;
  full)
    need_root full
    [ -s "/home/roman/.acme.sh/${host}_ecc/fullchain.cer" ] || { echo "install.sh: no certificate in /home/roman/.acme.sh/${host}_ecc/ yet, run the acme.sh --issue step first" >&2; exit 1; }
    sed '/^#HTTPS-BEGIN$/d;/^#HTTPS-END$/d' "$here/nginx/$host.conf" > "$vhost"
    [ -e "$enabled" ] || ln -s "$vhost" "$enabled"
    nginx -t && nginx -s reload
    echo "https://$host/ is live"
    ;;
  status)
    echo "user:    $(id ortplay 2>&1 | cut -c1-60)"
    echo "service: $(sv status ort-playground 2>&1 | head -1)"
    echo "vhost:   $(ls -l "$enabled" 2>&1 | cut -c1-90)"
    echo "cert:    $(ls -l "/home/roman/.acme.sh/${host}_ecc/fullchain.cer" 2>&1 | cut -c1-90)"
    echo "health:  $(curl -s -m 5 http://127.0.0.1:8780/health || echo 'no answer')"
    ;;
  *) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
