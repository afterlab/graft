"""Provenance written into saved images: the IPTC digital source type (XMP), the A1111 EXIF comment for jpeg and webp,
and an optional C2PA content-credentials manifest (c2pa-python, signed with the user's own certificate, or with a
throwaway self-signed one that readers show as an unknown signer)."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import graft as g
from PIL import Image

AI_SOURCE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
XMP_KEY = "XML:com.adobe.xmp"
USER_COMMENT = 0x9286
EXIF_IFD = 0x8769
CREDENTIALS = ["off", "unsigned", "signed"]

_XMP = (
    '<?xpacket begin="\N{ZERO WIDTH NO-BREAK SPACE}" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
    f'Iptc4xmpExt:DigitalSourceType="{AI_SOURCE}"/></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
)


def xmp_packet() -> bytes:
    return _XMP.encode("utf-8")


def exif_with_comment(text: str) -> Image.Exif:
    """EXIF holding `text` as UserComment the way A1111 writes it (UNICODE marker, UTF-16 big endian)."""
    exif = Image.Exif()
    exif.get_ifd(EXIF_IFD)[USER_COMMENT] = b"UNICODE\x00" + text.encode("utf-16-be")
    return exif


def read_user_comment(img: Image.Image) -> str | None:
    raw = img.getexif().get_ifd(EXIF_IFD).get(USER_COMMENT)
    if not isinstance(raw, bytes) or not raw.startswith(b"UNICODE\x00"):
        return None
    return raw[8:].decode("utf-16-be", errors="replace")


def _signer(cert_path: str, key_path: str):
    """A c2pa Signer: from the user's certificate chain and key files, or a throwaway self-signed key pair."""
    import c2pa
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    if cert_path or key_path:
        if not (cert_path and key_path):
            raise g.UserError("signed content credentials need both a certificate file and a key file")
        try:
            cert_pem, key_pem = Path(cert_path).expanduser().read_bytes(), Path(key_path).expanduser().read_bytes()
        except OSError as e:
            raise g.UserError(f"cannot read the content credentials certificate or key: {e.strerror or e}") from e
        key = serialization.load_pem_private_key(key_pem, password=None)
    else:
        # C2PA refuses a self-signed leaf: a throwaway root signs a throwaway leaf, and no reader trusts either.
        root_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
        now = dt.datetime.now(dt.timezone.utc)

        def issue(subject, public, issuer, issuer_key, ca):
            b = (
                x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)]))
                .issuer_name(issuer).public_key(public).serial_number(x509.random_serial_number())
                .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=30))
                .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
                .add_extension(x509.SubjectKeyIdentifier.from_public_key(public), critical=False)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()), critical=False)
            )
            if ca:
                b = b.add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
            else:
                b = b.add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
                b = b.add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
            return b.sign(issuer_key, hashes.SHA256())

        root_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Graft content credentials (untrusted root)")])
        root = issue("Graft content credentials (untrusted root)", root_key.public_key(), root_name, root_key, True)
        leaf = issue("Graft content credentials (unsigned)", key.public_key(), root_name, root_key, False)
        cert_pem = leaf.public_bytes(serialization.Encoding.PEM) + root.public_bytes(serialization.Encoding.PEM)
        key_pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    if isinstance(key, ec.EllipticCurvePrivateKey):
        alg = {256: c2pa.C2paSigningAlg.ES256, 384: c2pa.C2paSigningAlg.ES384, 521: c2pa.C2paSigningAlg.ES512}.get(key.curve.key_size)
    elif isinstance(key, rsa.RSAPrivateKey):
        alg = c2pa.C2paSigningAlg.PS256
    elif isinstance(key, ed25519.Ed25519PrivateKey):
        alg = c2pa.C2paSigningAlg.ED25519
    else:
        alg = None
    if alg is None:
        raise g.UserError("the content credentials key must be an EC (P-256, P-384, P-521), RSA or Ed25519 key")
    return c2pa.Signer.from_info(c2pa.C2paSignerInfo(alg, cert_pem, key_pem, None))


class Credentials:
    """Signs saved files in place with a C2PA manifest: who made it (Graft) and that it is AI generated."""

    def __init__(self, mode: str, cert_path: str = "", key_path: str = "", app_version: str = "") -> None:
        if mode not in CREDENTIALS:
            raise g.UserError(f"content_credentials must be one of {CREDENTIALS}, got {mode!r}")
        if mode == "signed" and not (cert_path.strip() and key_path.strip()):
            raise g.UserError("signed content credentials need a certificate file and a key file")
        self.enabled = mode != "off"
        self._signer = None
        self._paths = (cert_path.strip(), key_path.strip()) if mode == "signed" else ("", "")
        self._version = app_version or "0"

    def sign(self, path: Path) -> None:
        if not self.enabled:
            return
        try:
            import c2pa
        except ImportError as e:
            raise g.Dependency("content credentials need the c2pa-python package in the core nodes environment") from e
        if self._signer is None:
            self._signer = _signer(*self._paths)
        manifest = {
            "claim_generator_info": [{"name": "Graft", "version": self._version}],
            "title": path.name,
            "assertions": [{"label": "c2pa.actions", "data": {"actions": [{"action": "c2pa.created", "digitalSourceType": AI_SOURCE}]}}],
        }
        tmp = path.with_name(f".{path.stem}.c2pa{path.suffix}")
        try:
            with c2pa.Builder(manifest) as builder:
                builder.sign_file(str(path), str(tmp), self._signer)
            os.replace(tmp, path)
        except c2pa.C2paError as e:
            raise g.UserError(f"could not add content credentials to {path.name}: {e}") from e
        finally:
            tmp.unlink(missing_ok=True)
