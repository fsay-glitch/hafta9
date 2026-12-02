import sqlite3
from pathlib import Path

import ollama
import sqlite_vec
from pypdf import PdfReader

VERITABANI_YOLU = Path(__file__).resolve().parent / "hafiza.db"
PDF_YOLU = Path(__file__).resolve().parent / "oyun_rehberi.pdf"
EMBEDDING_MODELI = "bge-m3:latest"
VEKTOR_BOYUTU = 1024


def baglanti_kur(db_yolu: Path | str = VERITABANI_YOLU) -> sqlite3.Connection:
    """sqlite-vec eklentisi yüklenmiş veritabanı bağlantısı açar ve tabloları kurar."""
    con = sqlite3.connect(db_yolu)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    con.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_hafiza "
        f"USING vec0(id INTEGER PRIMARY KEY, vektor float[{VEKTOR_BOYUTU}])"
    )
    con.execute("CREATE TABLE IF NOT EXISTS metinler(id INTEGER PRIMARY KEY AUTOINCREMENT, icerik TEXT NOT NULL)")
    con.commit()
    return con


def metin_ekle(con: sqlite3.Connection, metin: str) -> int:
    """Metni ve gömme vektörünü veritabanına ekler, oluşan kayıt numarasını döndürür."""
    yanit = ollama.embeddings(model=EMBEDDING_MODELI, prompt=metin)
    vektor = yanit["embedding"]
    cur = con.execute("INSERT INTO metinler(icerik) VALUES(?)", (metin,))
    kayit_id = cur.lastrowid
    con.execute(
        "INSERT INTO vec_hafiza(id, vektor) VALUES(?, ?)",
        (kayit_id, sqlite_vec.serialize_float32(vektor)),
    )
    con.commit()
    return kayit_id


def en_yakin_ara(con: sqlite3.Connection, sorgu: str, k: int = 1) -> list[tuple[str, float]]:
    """Sorgunun anlamsal olarak en yakın k adet kaydını mesafe skoruyla döndürür."""
    sorgu_vektor = ollama.embeddings(model=EMBEDDING_MODELI, prompt=sorgu)["embedding"]
    imlec = con.execute(
        """
        SELECT m.icerik, v.distance
        FROM vec_hafiza v
        JOIN metinler m ON m.id = v.id
        WHERE v.vektor MATCH ? AND k = ?
        """,
        (sqlite_vec.serialize_float32(sorgu_vektor), k),
    )
    return [(satir[0], round(satir[1], 4)) for satir in imlec.fetchall()]


def pdf_yukle(con: sqlite3.Connection, pdf_yolu: Path = PDF_YOLU) -> int:
    """Oyun rehberi PDF dosyasındaki taktik maddelerini okuyup vektör tablosuna kaydeder."""
    adet = con.execute("SELECT COUNT(*) FROM metinler").fetchone()[0]
    if adet > 0 or not pdf_yolu.exists():
        return adet
    reader = PdfReader(pdf_yolu)
    tam_metin = "".join([sayfa.extract_text() or "" for sayfa in reader.pages])
    maddeler = [s.strip() for s in tam_metin.splitlines() if len(s.strip()) > 30]
    for madde in maddeler:
        metin_ekle(con, madde)
    return len(maddeler)


def main() -> None:
    """PDF rehberini okuyup vektör hafızasına aktarır ve örnek anlamsal arama yapar."""
    con = baglanti_kur()
    sayi = pdf_yukle(con)
    print(f"Hafıza hazır: {sayi} oyun taktiği indekslendi.")
    sorgu = "Mirage penceresini kapatmak için duman nereden atılır?"
    print(f"Sorgu: '{sorgu}'")
    for icerik, mesafe in en_yakin_ara(con, sorgu, k=1):
        print(f"  -> En Yakın Taktik (Mesafe: {mesafe}): {icerik}")
    con.close()


if __name__ == "__main__":
    main()
