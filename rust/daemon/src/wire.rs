//! Framing: a JSON header plus raw arrays, so that images are not encoded.
//!
//! `[u32 header length][u32 body length][header][body]`, big-endian. The
//! header's `arrays` maps a name to `{dtype, shape, at, len}` within the body.
//! The same frames go both ways, and to a device provider.

use std::collections::BTreeMap;
use std::io::{self, ErrorKind, Read, Write};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const MAX_HEADER: u32 = 16 << 20;
const MAX_BODY: u32 = 512 << 20;

/// An array as numpy describes it; the daemon only passes it on.
#[derive(Debug, Clone, PartialEq)]
pub struct Array {
    /// numpy's `dtype.str`, such as `|u1`.
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Arc<Vec<u8>>,
}

pub type Arrays = BTreeMap<String, Array>;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Message {
    pub header: Map<String, Value>,
    pub arrays: Arrays,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    at: usize,
    len: usize,
}

fn invalid(what: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, what)
}

impl Message {
    pub fn new(header: Value) -> Self {
        let Value::Object(header) = header else {
            unreachable!("headers are written as object literals")
        };
        Self {
            header,
            arrays: Arrays::new(),
        }
    }

    pub fn write(&self, out: &mut impl Write) -> io::Result<()> {
        let mut header = self.header.clone();
        let mut at = 0;
        let mut entries = Map::new();
        for (name, a) in &self.arrays {
            let entry = Entry {
                dtype: a.dtype.clone(),
                shape: a.shape.clone(),
                at,
                len: a.data.len(),
            };
            at += entry.len;
            entries.insert(name.clone(), serde_json::to_value(entry)?);
        }
        header.insert("arrays".into(), entries.into());
        let header = serde_json::to_vec(&header)?;
        let size = |n: usize, max: u32| {
            u32::try_from(n)
                .ok()
                .filter(|&n| n <= max)
                .ok_or_else(|| invalid("message too large"))
        };
        let mut head = Vec::with_capacity(8 + header.len());
        head.extend(size(header.len(), MAX_HEADER)?.to_be_bytes());
        head.extend(size(at, MAX_BODY)?.to_be_bytes());
        head.extend(header);
        out.write_all(&head)?;
        for a in self.arrays.values() {
            out.write_all(&a.data)?;
        }
        out.flush()
    }

    /// The next message; `None` if the peer closed the connection in between.
    pub fn read(input: &mut impl Read) -> io::Result<Option<Self>> {
        let mut head = [0; 8];
        loop {
            match input.read(&mut head[..1]) {
                Ok(0) => return Ok(None),
                Ok(_) => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        input.read_exact(&mut head[1..])?;
        let [h0, h1, h2, h3, b0, b1, b2, b3] = head;
        let header_len = u32::from_be_bytes([h0, h1, h2, h3]);
        let body_len = u32::from_be_bytes([b0, b1, b2, b3]);
        if header_len > MAX_HEADER || body_len > MAX_BODY {
            return Err(invalid("message too large"));
        }
        let mut header = vec![0; header_len as usize];
        input.read_exact(&mut header)?;
        let mut body = vec![0; body_len as usize];
        input.read_exact(&mut body)?;

        let mut header: Map<String, Value> = serde_json::from_slice(&header)?;
        let entries: BTreeMap<String, Entry> = match header.remove("arrays") {
            Some(v) => serde_json::from_value(v)?,
            None => BTreeMap::new(),
        };
        let mut arrays = Arrays::new();
        for (name, e) in entries {
            let data =
                e.at.checked_add(e.len)
                    .and_then(|end| body.get(e.at..end))
                    .ok_or_else(|| invalid(format!("array {name:?} is outside the message")))?;
            let array = Array {
                dtype: e.dtype,
                shape: e.shape,
                data: Arc::new(data.to_vec()),
            };
            arrays.insert(name, array);
        }
        Ok(Some(Self { header, arrays }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn array(bytes: &[u8]) -> Array {
        Array {
            dtype: "|u1".into(),
            shape: vec![bytes.len()],
            data: Arc::new(bytes.to_vec()),
        }
    }

    #[test]
    fn a_message_survives_the_wire() {
        let mut m = Message::new(json!({"op": "x", "q": [0.1, -1e-300]}));
        m.arrays.insert("a".into(), array(&[1, 2, 3]));
        m.arrays.insert("b".into(), array(&[4]));
        let mut bytes = Vec::new();
        m.write(&mut bytes).unwrap();
        m.write(&mut bytes).unwrap();
        let mut input = bytes.as_slice();
        assert_eq!(Message::read(&mut input).unwrap(), Some(m.clone()));
        assert_eq!(Message::read(&mut input).unwrap(), Some(m));
        assert_eq!(Message::read(&mut input).unwrap(), None);
    }

    #[test]
    fn broken_messages_are_errors() {
        let mut bytes = Vec::new();
        Message::new(json!({})).write(&mut bytes).unwrap();
        assert!(Message::read(&mut &bytes[..bytes.len() - 1]).is_err());
        assert!(Message::read(&mut &[0xff; 8][..]).is_err());
        let header = br#"{"arrays":{"a":{"dtype":"|u1","shape":[9],"at":1,"len":9}}}"#;
        let mut lying = u32::try_from(header.len()).unwrap().to_be_bytes().to_vec();
        lying.extend([0; 4]);
        lying.extend(header);
        assert!(Message::read(&mut lying.as_slice()).is_err());
    }
}
