"""Email and password accounts. Passwords are stored as salted scrypt hashes."""
import hashlib, hmac, secrets, sqlite3

sessions = {}

def db():
    con = sqlite3.connect("users.db")
    con.execute("create table if not exists users(email text primary key, salt blob, hash blob)")
    return con

def digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)

def register(email, password):
    salt = secrets.token_bytes(16)
    con = db()
    try:
        with con: con.execute("insert into users values(?,?,?)", (email, salt, digest(password, salt)))
    except sqlite3.IntegrityError:
        return False
    finally:
        con.close()
    return True

def check(email, password):
    con = db()
    row = con.execute("select salt, hash from users where email=?", (email,)).fetchone()
    con.close()
    return bool(row) and hmac.compare_digest(row[1], digest(password, row[0]))

def start_session(email):
    token = secrets.token_urlsafe(32)
    sessions[token] = email
    return token

def tasks_db():
    con = sqlite3.connect("users.db")
    con.execute("create table if not exists tasks(id integer primary key, email text, created text default current_timestamp, title text, steps text)")
    return con

def query(sql, args=()):
    con = tasks_db()
    with con:
        rows = con.execute(sql, args).fetchall()
    con.close()
    return rows
