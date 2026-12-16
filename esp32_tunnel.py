"""
esp32_tunnel.py  -  Jembatan ESP32-CAM -> web deploy (JALANKAN DI LAPTOP, BUKAN DI SERVER)

Fungsi:
  1. Mencari alamat ESP32-CAM (atau memakai alamat yang kamu ketik).
  2. Mengecek bahwa /capture mengembalikan foto JPEG.
  3. Membuat link publik https://xxxx.trycloudflare.com ke ESP32 lewat cloudflared.
  4. Menyalin link itu ke clipboard (Windows) supaya tinggal ditempel di halaman /live.

Skrip ini HANYA MEMBACA dari ESP32 (GET /capture). Tidak mengubah, flash, atau
mengatur apa pun di alat, sesuai aturan panduan kelas.

Syarat:
  - Laptop dan ESP32 berada di jaringan yang sama (mis. hotspot HP, setelah ESP32
    dimasukkan ke hotspot lewat form "Atur Wi-Fi Kelas"), dan laptop punya internet.
  - cloudflared terpasang:  winget install Cloudflare.cloudflared

Pemakaian:
  python esp32_tunnel.py                    # cari otomatis
  python esp32_tunnel.py 192.168.43.57      # pakai IP sendiri
  python esp32_tunnel.py http://shoesense-cam.local

Hentikan dengan Ctrl+C. Link langsung mati setelah itu.
"""
import json
import re
import shutil
import socket
import subprocess
import sys
import urllib.request

UDP_PORT = 4210
UDP_MESSAGE = b"SHOESENSE_DISCOVER"
FALLBACKS = ["192.168.4.1", "shoesense-cam.local"]
LINK_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")

# Tanpa proxy sistem, supaya request ke ESP32 langsung
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def normalisasi(raw):
    raw = raw.strip().rstrip("/")
    if "://" not in raw:
        raw = "http://" + raw
    return raw


def cek_capture(base, timeout=6):
    """True kalau {base}/capture membalas gambar."""
    try:
        req = urllib.request.Request(
            base + "/capture",
            headers={"Connection": "close", "User-Agent": "esp32-tunnel/1.0"},
        )
        with _OPENER.open(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            data = resp.read(2 * 1024 * 1024)
        return ctype.startswith("image/") and len(data) > 1000
    except Exception:
        return False


def cari_udp(timeout=3):
    """Broadcast UDP (panduan kelas: port 4210). Mengembalikan daftar kandidat alamat."""
    kandidat = []
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.settimeout(timeout)
        s.sendto(UDP_MESSAGE, ("255.255.255.255", UDP_PORT))
        while True:
            data, (ip, _port) = s.recvfrom(2048)
            teks = data.decode("utf-8", "ignore")
            # Balasan bisa berupa JSON berisi IP; kalau tidak, pakai alamat pengirim
            try:
                j = json.loads(teks)
                for k in ("ip", "wifi_ip", "sta_ip", "ap_ip", "url", "stream_url"):
                    v = j.get(k) if isinstance(j, dict) else None
                    if v:
                        kandidat.append(normalisasi(str(v)))
            except Exception:
                pass
            kandidat.append("http://" + ip)
    except Exception:
        pass
    finally:
        s.close()
    # buang duplikat, jaga urutan
    return list(dict.fromkeys(kandidat))


def temukan_esp32(arg):
    if arg:
        base = normalisasi(arg)
        print(f"Mengecek {base}/capture ...")
        return base if cek_capture(base) else None

    print("Mencari ESP32 lewat UDP (port 4210) ...")
    for base in cari_udp():
        print(f"  kandidat: {base}")
        if cek_capture(base):
            return base
    for host in FALLBACKS:
        base = "http://" + host
        print(f"Mencoba {base} ...")
        if cek_capture(base):
            return base
    return None


def salin_clipboard(teks):
    try:
        if sys.platform.startswith("win"):
            subprocess.run("clip", input=teks.encode("utf-16le"), check=True, shell=True)
            return True
        if sys.platform == "darwin":
            subprocess.run(["pbcopy"], input=teks.encode(), check=True)
            return True
    except Exception:
        pass
    return False


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None

    if not shutil.which("cloudflared"):
        print("cloudflared belum terpasang.\n"
              "Pasang dulu (sekali saja):  winget install Cloudflare.cloudflared\n"
              "Lalu tutup dan buka lagi terminalnya.")
        sys.exit(1)

    base = temukan_esp32(arg)
    if not base:
        print("\nESP32 tidak ketemu atau /capture tidak membalas foto.\n"
              "- Pastikan laptop satu jaringan dengan ESP32 (mis. hotspot yang sama).\n"
              "- Tes manual di browser: http://IP-ESP32/capture (tutup tab setelahnya).\n"
              "- Atau ketik IP sendiri:  python esp32_tunnel.py 192.168.43.57")
        sys.exit(1)

    print(f"\nESP32 OK: {base}/capture membalas foto.")
    print("Membuat link tunnel (tunggu beberapa detik) ...\n")

    proc = subprocess.Popen(
        ["cloudflared", "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", base],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    link = None
    try:
        for baris in proc.stdout:
            if not link:
                m = LINK_RE.search(baris)
                if m:
                    link = m.group(0)
                    print("=" * 62)
                    print("LINK ESP32 UNTUK WEB DEPLOY:")
                    print(f"\n   {link}\n")
                    if salin_clipboard(link):
                        print("(sudah disalin ke clipboard, tinggal Ctrl+V)")
                    print("Buka halaman /live di web deploy -> Sumber: ESP32-CAM ->")
                    print("tempel link di kolom alamat -> Mulai. Pakai interval 5 atau 10 detik.")
                    print("Hentikan dengan Ctrl+C setelah selesai (link ikut mati).")
                    print("=" * 62 + "\n")
            if proc.poll() is not None:
                break
    except KeyboardInterrupt:
        print("\nMenghentikan tunnel ...")
    finally:
        # Tekan Ctrl+C dua kali pun tidak menimbulkan error panjang
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
        except KeyboardInterrupt:
            proc.kill()
    if not link:
        print("Link tidak berhasil dibuat. Cek koneksi internet laptop.")
        sys.exit(1)


if __name__ == "__main__":
    main()