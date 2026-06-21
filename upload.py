import argparse
import os
import re
from pathlib import Path

from modelscope.hub.api import HubApi, ModelScopeConfig
from requests.exceptions import HTTPError


def parse_args():
    parser = argparse.ArgumentParser(
        description='Upload a local model directory to ModelScope.',
    )
    parser.add_argument(
        '--model-id',
        required=True,
        help='Target ModelScope repo id, for example: your_name/your_model',
    )
    parser.add_argument(
        '--repo-type',
        choices=['model', 'dataset'],
        default='model',
        help='Target ModelScope repository type',
    )
    parser.add_argument(
        '--local-dir',
        required=True,
        help='Local model directory to upload',
    )
    parser.add_argument(
        '--token',
        default='ms-cd5a34e5-fe12-42d5-8edc-550f00f3b04f',
        help='ModelScope access token, defaults to MODELSCOPE_TOKEN',
    )
    parser.add_argument(
        '--visibility',
        type=int,
        default=5,
        help='Repository visibility, usually 1 for private and 5 for public',
    )
    parser.add_argument(
        '--license',
        default='Apache License 2.0',
        help='Model license when creating the remote repository',
    )
    parser.add_argument(
        '--chinese-name',
        default=None,
        help='Optional Chinese display name for the model',
    )
    parser.add_argument(
        '--commit-message',
        default='upload model',
        help='Commit message for this upload',
    )
    parser.add_argument(
        '--revision',
        default='master',
        help='Target branch name, default is master',
    )
    parser.add_argument(
        '--tag',
        default=None,
        help='Optional tag to associate with this upload',
    )
    parser.add_argument(
        '--ignore-file-pattern',
        nargs='*',
        default=None,
        help='Optional ignore patterns, for example: *.tmp *.log',
    )
    parser.add_argument(
        '--lfs-suffix',
        nargs='*',
        default=['*.safetensors', '*.bin', '*.pt', '*.ckpt', '*.pth'],
        help='File patterns to upload through Git LFS',
    )
    return parser.parse_args()


def ensure_local_dir(local_dir: str) -> Path:
    path = Path(local_dir).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f'Local directory does not exist: {path}')
    if not path.is_dir():
        raise NotADirectoryError(f'Local path is not a directory: {path}')
    return path


def validate_model_id(model_id: str):
    if '/' not in model_id:
        raise ValueError(
            'Invalid --model-id. Expected format: owner/model_name, '
            'for example: gotobn8/ta-lingbot-2000',
        )

    owner, name = model_id.split('/', 1)
    if not owner or not name:
        raise ValueError(
            'Invalid --model-id. Both owner and model name are required.',
        )

    if not re.fullmatch(r'[A-Za-z0-9._-]+', name):
        raise ValueError(
            'Invalid model name. Please use only letters, numbers, ".", "_" or "-".',
        )


def login(api: HubApi, token: str | None):
    saved_token = token or ModelScopeConfig.get_token()
    if not saved_token:
        raise ValueError(
            'No ModelScope token found. Please pass --token or set MODELSCOPE_TOKEN.',
        )
    api.login(saved_token)
    return saved_token


def ensure_remote_repo(
    api: HubApi,
    model_id: str,
    repo_type: str,
    visibility: int,
    license_name: str,
    chinese_name: str | None,
    token: str,
):
    if repo_type == 'dataset':
        visibility_name = 'public' if visibility == 5 else 'private'
        api.create_repo(
            repo_id=model_id,
            repo_type='dataset',
            visibility=visibility_name,
            license=license_name,
            chinese_name=chinese_name,
            token=token,
            exist_ok=True,
            create_default_config=False,
        )
        print(f'Remote dataset repository exists or was created: {model_id}')
        return

    try:
        api.create_model(
            model_id=model_id,
            visibility=visibility,
            license=license_name,
            chinese_name=chinese_name,
            token=token,
        )
        print(f'Created remote repository: {model_id}')
    except HTTPError as exc:
        response = exc.response
        if response is not None and response.status_code == 400:
            username = None
            try:
                username, _ = ModelScopeConfig.get_user_info()
            except Exception:
                pass

            owner = model_id.split('/', 1)[0] if '/' in model_id else None
            name = model_id.split('/', 1)[1] if '/' in model_id else None
            if (
                owner
                and username
                and owner == username
                and name
                and re.fullmatch(r'[A-Za-z0-9._-]+', name)
            ):
                print(f'Remote repository already exists or is writable: {model_id}')
                return

            hint_lines = [
                f'Failed to create remote repository: {model_id}',
                'ModelScope returned HTTP 400 Bad Request.',
                'Please check:',
                '1. --model-id must be in the format owner/model_name',
                '2. owner must be your username or an organization you can write to',
                '3. model_name should avoid special characters outside letters, numbers, ".", "_" and "-"',
                '4. if the repo already exists, make sure you are using the exact existing model id',
            ]
            if username:
                hint_lines.append(f'Current logged-in user: {username}')
            if owner and username and owner != username:
                hint_lines.append(
                    f'Your model owner is "{owner}", which does not match the current user "{username}".',
                )
            raise ValueError('\n'.join(hint_lines)) from exc
        raise
    except Exception as exc:
        message = str(exc).lower()
        if 'already exists' in message or '409' in message or 'exist' in message:
            print(f'Remote repository already exists: {model_id}')
            return
        raise


def main():
    args = parse_args()
    validate_model_id(args.model_id)
    local_dir = ensure_local_dir(args.local_dir)

    api = HubApi()
    token = login(api, args.token)

    ensure_remote_repo(
        api=api,
        model_id=args.model_id,
        repo_type=args.repo_type,
        visibility=args.visibility,
        license_name=args.license,
        chinese_name=args.chinese_name,
        token=token,
    )

    if args.repo_type == 'dataset':
        result = api.upload_folder(
            repo_id=args.model_id,
            repo_type='dataset',
            folder_path=str(local_dir),
            commit_message=args.commit_message,
            revision=args.revision,
            ignore_patterns=args.ignore_file_pattern,
            token=token,
        )
    else:
        result = api.push_model(
            model_id=args.model_id,
            model_dir=str(local_dir),
            visibility=args.visibility,
            license=args.license,
            chinese_name=args.chinese_name,
            commit_message=args.commit_message,
            tag=args.tag,
            revision=args.revision,
            ignore_file_pattern=args.ignore_file_pattern,
            lfs_suffix=args.lfs_suffix,
            token=token,
        )

    print(f'Upload completed: {args.model_id}')
    if result is not None:
        print(result)


if __name__ == '__main__':
    main()
