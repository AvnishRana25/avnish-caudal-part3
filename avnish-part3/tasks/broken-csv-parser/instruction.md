# Quoted-field support in the CSV reader

`fastcsv.read_rows()` splits on commas without respecting quotes, so a field containing a comma
is broken into two. Add support for double-quoted fields, including escaped quotes ("") inside
a quoted field and newlines inside a quoted field.

Rows with an inconsistent number of fields should raise `MalformedRow` naming the 1-based line
number. Files must continue to stream: peak memory must not grow with file size.
