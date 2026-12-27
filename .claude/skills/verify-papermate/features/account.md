# Access and workspace

Verify the complete local account lifecycle against the web UI and its private worker.

## Sub-features

Registration, team and project selection, password change, sign-out and fresh login.

## How to get to it (user POV)

Register from the login screen. Use 团队管理 → 项目与团队 to switch projects, then 账户与设置 → 修改密码 to revoke old sessions.

## Driving it with Playwright

Preconditions: the isolated server is healthy and the account database is empty.

**Register**

`self.btn("创建账户").click()`

The heading becomes 论文工作台. SQLite contains only Lin and the file chooser is usable.

**Change password**

`self.btn("更新密码并退出").click()`

The login form replaces the workspace. Logging in with the new password brings back the original default project's saved notebook.

## Gotchas

Closed production registration is covered by `scripts/test_runtime_configuration.py`. The browser test deliberately uses an isolated local registration policy.

## Sign out on all devices

Run `python scripts/verify_notes_ui.py --browser msedge --no-screenshots` for the same account in two windows. Cancel 退出所有设备 once, then confirm it. A subsequent draft edit in the other window must return to the sign-in page. Both earlier drafts must remain unchanged, and the account must be able to sign in with the same password.
