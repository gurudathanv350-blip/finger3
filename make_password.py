from getpass import getpass
from hashlib import scrypt
from secrets import token_bytes

if __name__=='__main__':
    password=getpass('New admin password (at least 14 characters): ')
    if len(password)<14: raise SystemExit('Password is too short.')
    if password!=getpass('Repeat password: '): raise SystemExit('Passwords do not match.')
    salt=token_bytes(16)
    print(f'FP_ADMIN_VERIFIER = "{salt.hex()}:{scrypt(password.encode(),salt=salt,n=16384,r=8,p=1,dklen=32).hex()}"')
