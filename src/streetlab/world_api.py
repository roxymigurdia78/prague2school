"""Atlas project key loading; old Marble credentials are deliberately ignored."""
import os
from streetlab.paths import ROOT


def load_api_key():
    for name in ('ATLAS_API_KEY', 'WLT_API_KEY'):
        value = os.environ.get(name, '').strip()
        if value:
            return value
    values = {}
    if (ROOT / '.env').exists():
        for line in (ROOT / '.env').read_text(encoding='utf-8-sig').splitlines():
            name, sep, value = line.strip().partition('=')
            if sep and name.strip() in ('ATLAS_API_KEY', 'WLT_API_KEY'):
                values[name.strip()] = value.strip().strip('\"\'').strip()
    return values.get('ATLAS_API_KEY') or values.get('WLT_API_KEY', '')


def main():
    print('Atlasのキー：' + ('設定済み' if load_api_key() else '未設定（.env の ATLAS_API_KEY を設定してください）'))
    print('この確認では通信・生成を行いません。残高はAtlasの開発者画面で確認してください。')
    return 0 if load_api_key() else 1
