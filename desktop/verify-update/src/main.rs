//! Checks update files with the verifier the installed app uses.
//!
//!     cargo run --manifest-path desktop/verify-update/Cargo.toml -- PUBLIC_KEY_FILE VERSION FILE...
//!
//! CI runs it on every platform's packages, so a signature from
//! desktop/scripts/update_signature.py that an app would refuse fails the build.

use base64::{engine::general_purpose::STANDARD, Engine};
use minisign_verify::{PublicKey, Signature};

fn text(encoded: &str) -> String {
    String::from_utf8(STANDARD.decode(encoded.trim()).expect("base64")).expect("text")
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let key_file = arguments.next().expect("a public key file");
    let version = arguments.next().expect("a version");
    let key = PublicKey::decode(&text(&std::fs::read_to_string(key_file).expect("the public key file"))).expect("a public key");
    let mut checked = 0;
    for file in arguments {
        let signature = std::fs::read_to_string(format!("{file}.sig")).expect("a signature beside the file");
        let signature = Signature::decode(&text(&signature)).expect("a signature");
        key.verify(&std::fs::read(&file).expect("the file"), &signature, true).unwrap_or_else(|error| panic!("{file}: {error}"));
        let signed = signature.trusted_comment().split('\t').any(|part| part == format!("version:{version}"));
        assert!(signed, "{file}: not signed for version {version}");
        println!("accepted: {file}");
        checked += 1;
    }
    assert!(checked > 0, "no files to check");
}
