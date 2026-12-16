"""
patch_live_suara.py  -  Menambah dukungan REKAMAN SUARA (mp3) ke templates/live.html

Cara pakai (dari folder proyek):
    python patch_live_suara.py                      # memakai templates/live.html
    python patch_live_suara.py path/ke/live.html    # atau tulis path sendiri

Yang dilakukan:
  - Kalau static/audio/rapi.mp3 dan static/audio/berantakan.mp3 ADA -> itu yang diputar
    (jalan tanpa internet dan tanpa suara sistem Windows).
  - Kalau file-nya TIDAK ada -> perilaku lama (suara sistem + nada) tetap dipakai.
  - File asli dicadangkan ke live.html.bak. Kalau ada bagian yang tidak cocok,
    TIDAK ada yang diubah.
"""
import os
import shutil
import sys

BLOCK = '''
    // ===== REKAMAN SUARA (opsional) =====
    // Kalau file mp3 ada di static/audio/, rekaman itu yang diputar. Kalau tidak ada, dipakai suara sistem + nada.
    const KLIP_URL = { rapi: "/static/audio/rapi.mp3", berantakan: "/static/audio/berantakan.mp3" };
    const klip = {};
    const klipSiap = { rapi: false, berantakan: false };
    for (const k of Object.keys(KLIP_URL)) {
        const a = new Audio(KLIP_URL[k]);
        a.preload = "auto";
        a.addEventListener("canplaythrough", () => { klipSiap[k] = true; });
        a.addEventListener("error", () => { klipSiap[k] = false; });
        klip[k] = a;
    }
    function stopKlip() {
        for (const k in klip) { try { klip[k].pause(); klip[k].currentTime = 0; } catch (e) { /* abaikan */ } }
    }
    function playKlip(state) {     // true = rekaman diputar; false = tidak tersedia -> pakai suara sistem
        if (!klipSiap[state]) return false;
        stopKlip();
        if (window.speechSynthesis) window.speechSynthesis.cancel();
        const p = klip[state].play();
        if (p && p.catch) p.catch(() => {});
        return true;
    }
    function primeKlip() {         // dipanggil dari klik Mulai: "membuka kunci" pemutaran audio di browser
        for (const k in klip) {
            const a = klip[k];
            try {
                a.muted = true;
                const p = a.play();
                if (p && p.then) p.then(() => { a.pause(); a.currentTime = 0; a.muted = false; }).catch(() => { a.muted = false; });
                else { a.pause(); a.muted = false; }
            } catch (e) { a.muted = false; }
        }
    }'''

PATCHES = [
    ("konstanta suara",
     'const SUARA_BERANTAKAN = "Berantakan. Tolong segera rapikan.";',
     'const SUARA_BERANTAKAN = "Berantakan. Tolong segera rapikan.";' + BLOCK),
    ("unlockAudio",
     '} catch (e) { /* tanpa audio pun halaman tetap jalan */ }',
     '} catch (e) { /* tanpa audio pun halaman tetap jalan */ }\n        primeKlip();'),
    ("playAlert berantakan",
     'setTimeout(() => speak(SUARA_BERANTAKAN), 700);',
     'setTimeout(() => { if (!playKlip("berantakan")) speak(SUARA_BERANTAKAN); }, 700);'),
    ("playAlert rapi",
     'setTimeout(() => speak(SUARA_RAPI), 500);',
     'setTimeout(() => { if (!playKlip("rapi")) speak(SUARA_RAPI); }, 500);'),
    ("announceResult",
     'if (!("speechSynthesis" in window)) { playAlert(state); return; }',
     'if (playKlip(state)) return;                // rekaman suara ada -> cukup itu\n'
     '        if (!("speechSynthesis" in window)) { playAlert(state); return; }'),
    ("stop()",
     'if ("speechSynthesis" in window) window.speechSynthesis.cancel();',
     'if ("speechSynthesis" in window) window.speechSynthesis.cancel();\n        stopKlip();'),
]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("templates", "live.html")
    if not os.path.exists(path):
        print(f"File tidak ditemukan: {path}\nJalankan dari folder proyek, atau tulis path-nya.")
        sys.exit(1)

    raw = open(path, encoding="utf-8", newline="").read()
    crlf = "\r\n" in raw
    s = raw.replace("\r\n", "\n")

    if "KLIP_URL" in s:
        print("live.html ini sudah dipatch sebelumnya. Tidak ada yang diubah.")
        return

    for nama, old, _ in PATCHES:
        n = s.count(old)
        if n != 1:
            print(f"GAGAL: bagian '{nama}' ditemukan {n}x (seharusnya 1x).\n"
                  "Kemungkinan live.html-mu versi lain. TIDAK ADA yang diubah.")
            sys.exit(1)

    for _, old, new in PATCHES:
        s = s.replace(old, new, 1)

    shutil.copyfile(path, path + ".bak")
    if crlf:
        s = s.replace("\n", "\r\n")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(s)

    print(f"Berhasil. Cadangan: {path}.bak")
    folder = os.path.join("static", "audio")
    for nama in ("rapi.mp3", "berantakan.mp3"):
        ada = os.path.exists(os.path.join(folder, nama))
        print(f"  {os.path.join(folder, nama)}: {'ada' if ada else 'BELUM ADA (akan memakai suara sistem)'}")


if __name__ == "__main__":
    main()