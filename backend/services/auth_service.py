"""
登录认证服务
- 账号: .env 中 APP_USERS (格式: "user1:pass1,user2:pass2")
- 会话: HMAC-SHA256 签名的 HttpOnly Cookie，无额外依赖
"""
import os
import time
import hmac
import base64
import hashlib
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

COOKIE_NAME = 'rice_session'
SESSION_TTL = 12 * 3600        # 未勾选"记住登录": 12 小时
REMEMBER_TTL = 7 * 24 * 3600   # 勾选"记住登录": 7 天

_DEFAULT_USERS = {'admin': 'admin123'}


class AuthService:
    """固定账号 + 签名 Cookie 会话认证"""

    def __init__(self):
        self._users = self._load_users()
        secret = os.environ.get('SESSION_SECRET', '').strip()
        if secret:
            self._secret = secret
        else:
            self._secret = base64.urlsafe_b64encode(os.urandom(32)).decode()
            logger.warning(
                "SESSION_SECRET 未设置，已使用临时随机密钥 (服务重启后需重新登录)；"
                "建议在 .env 中配置固定的 SESSION_SECRET"
            )

    @staticmethod
    def _load_users() -> Dict[str, str]:
        raw = os.environ.get('APP_USERS', '').strip()
        users: Dict[str, str] = {}
        for item in raw.split(','):
            item = item.strip()
            if not item or ':' not in item:
                continue
            name, pwd = item.split(':', 1)
            if name.strip() and pwd:
                users[name.strip()] = pwd
        if not users:
            logger.warning("APP_USERS 未配置或格式无效，使用默认账号 admin / admin123，请在 .env 中修改")
            return dict(_DEFAULT_USERS)
        return users

    def verify_credentials(self, username: str, password: str) -> bool:
        expected = self._users.get(username)
        if expected is None:
            return False
        return hmac.compare_digest(expected.encode(), password.encode())

    def _sign(self, payload_b64: str) -> str:
        return hmac.new(self._secret.encode(), payload_b64.encode(), hashlib.sha256).hexdigest()

    def create_token(self, username: str, ttl: int) -> str:
        """生成签名 token: base64(username:expires).signature"""
        payload = f"{username}:{int(time.time()) + ttl}"
        b64 = base64.urlsafe_b64encode(payload.encode()).decode()
        return f"{b64}.{self._sign(b64)}"

    def verify_token(self, token: Optional[str]) -> Optional[str]:
        """校验 token，有效则返回用户名，否则返回 None"""
        if not token or '.' not in token:
            return None
        b64, sig = token.rsplit('.', 1)
        if not hmac.compare_digest(self._sign(b64), sig):
            return None
        try:
            payload = base64.urlsafe_b64decode(b64.encode()).decode()
            username, expires_str = payload.rsplit(':', 1)
            if int(expires_str) < int(time.time()):
                return None
            if username not in self._users:
                return None
            return username
        except Exception:
            return None
