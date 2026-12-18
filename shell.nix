# shell.nix — dev/run environment for the unhardcoded host.
#   nix-shell            # runtime deps
#   nix-shell --run 'python -m pytest tests -q'   # with test deps
{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  buildInputs = [
    (pkgs.python3.withPackages (ps: with ps; [
      lupa httpx fastapi uvicorn pydantic
      boto3
      tiktoken
      psycopg psycopg-pool
      pytest pytest-asyncio jsonschema
      behave requests selenium   # e2e (behave drives the live stack at BASE_URL)
    ]))
  ];
}
