"""Title scope: a session is titled by its opening exchange, never by its last turn.

Regression shape this guards: after the opening title attempt failed (or was
rejected), the automatic path re-titled the session from the LATEST exchange on
the next turn, so a long session ended up named after whatever the last request
happened to be ("search for similar issues", "answer in Korean"). Forked and
compaction-continuation sessions hit that on their very first automatic attempt,
because they start with the copied history (exchange count > 1).

Contract after the fix:
  * `_title_exchange_for_unresolved_title` always returns the opening
    user+assistant pair, scanning past consecutive opening user rows.
  * Recent real user requests are given to the model as CONTEXT (`_title_context_samples`),
    so a warm-up opener ("can you take a look at this") still gets anchored by
    what the work became — without letting the last request become the title.
"""
from unittest.mock import MagicMock

import api.profiles as profiles_api
import api.streaming as streaming


# --- exchange selection -----------------------------------------------------


def test_selector_uses_opening_exchange_for_fork_shaped_transcripts():
    # A forked session copies the parent's history: several exchanges exist
    # before the user types anything new. The opener must still win.
    messages = [
        {'role': 'user', 'content': '카카오 AI top 100 대회 준비를 도와줘'},
        {'role': 'assistant', 'content': '준비 절차를 정리했습니다.'},
        {'role': 'user', 'content': '계속 진행해줘'},
        {'role': 'assistant', 'content': '이어서 진행합니다.'},
        {'role': 'user', 'content': '비슷한 이슈 찾아줘'},
        {'role': 'assistant', 'content': '유사 이슈 3건을 찾았습니다.'},
    ]
    assert streaming._title_exchange_for_unresolved_title(messages) == (
        '카카오 AI top 100 대회 준비를 도와줘',
        '준비 절차를 정리했습니다.',
    )


def test_selector_scans_past_consecutive_opening_user_rows():
    # Queued opening turns must not yield an empty assistant snippet — an empty
    # pair used to leave the title unsettled until a later turn took over.
    messages = [
        {'role': 'user', 'content': 'Opening question about certificates'},
        {'role': 'user', 'content': 'Queued follow-up'},
        {'role': 'assistant', 'content': '## Real first answer'},
        {'role': 'user', 'content': 'Latest request'},
        {'role': 'assistant', 'content': 'Latest answer'},
    ]
    user_text, assistant_text = streaming._title_exchange_for_unresolved_title(messages)
    assert user_text == 'Opening question about certificates'
    assert assistant_text == '## Real first answer'


def test_selector_never_borrows_a_later_assistant_reply():
    # Openers with no assistant text anywhere must stay empty rather than pair
    # the opener with some later turn's answer.
    messages = [
        {'role': 'user', 'content': 'Only question'},
        {'role': 'assistant', 'content': ''},
    ]
    assert streaming._title_exchange_for_unresolved_title(messages) == ('Only question', '')


# --- context samples --------------------------------------------------------


def test_context_samples_return_recent_real_requests_without_the_opener():
    messages = [
        {'role': 'user', 'content': '이거 좀 봐줘'},
        {'role': 'assistant', 'content': '무엇을 도와드릴까요?'},
        {'role': 'user', 'content': 'WebUI 제목 생성 버그를 고쳐줘'},
        {'role': 'assistant', 'content': '코드를 확인하겠습니다.'},
        {'role': 'user', 'content': '계속'},
        {'role': 'assistant', 'content': '진행 중입니다.'},
        {'role': 'user', 'content': '비슷한 이슈도 찾아줘'},
        {'role': 'assistant', 'content': '찾았습니다.'},
    ]
    samples = streaming._title_context_samples(messages)
    assert samples == ['계속', '비슷한 이슈도 찾아줘']
    assert '이거 좀 봐줘' not in samples


def test_context_samples_skip_internal_webui_user_rows():
    # Background completions, delegation results and out-of-band steers are
    # role='user' rows but carry no user request.
    messages = [
        {'role': 'user', 'content': 'First real request'},
        {'role': 'assistant', 'content': 'Working on it.'},
        {
            'role': 'user',
            'content': '[IMPORTANT: Background process proc_1 completed (exit_code=0).]',
        },
        {
            'role': 'user',
            'content': '[ASYNC DELEGATION BATCH COMPLETE — deleg_1] results below',
        },
        {'role': 'user', 'content': '[OUT-OF-BAND USER MESSAGE — steer] use the local branch'},
        {'role': 'user', 'content': 'Second real request'},
    ]
    assert streaming._title_context_samples(messages) == ['Second real request']


def test_context_samples_are_capped_and_truncated():
    long_request = '요' * 400
    messages = [
        {'role': 'user', 'content': 'First request'},
        {'role': 'user', 'content': 'middle request'},
        {'role': 'user', 'content': long_request},
    ]
    samples = streaming._title_context_samples(messages)
    assert len(samples) == 2
    assert samples[-1] == '요' * 200
    assert streaming._title_context_samples(messages, limit=0) == []


def test_context_samples_empty_for_single_exchange():
    messages = [
        {'role': 'user', 'content': 'Only request'},
        {'role': 'assistant', 'content': 'Only answer'},
    ]
    assert streaming._title_context_samples(messages) == []


def test_opening_exchange_skips_injected_user_rows():
    # A background completion can arrive before the human's first turn (a
    # wakeup turn). It must not become the session's opening request.
    messages = [
        {
            'role': 'user',
            'content': '[IMPORTANT: Background process proc_1 completed (exit_code=0).]',
        },
        {'role': 'assistant', 'content': 'Job done.'},
        {'role': 'user', 'content': '실제로 부탁하고 싶은 작업은 이거야'},
        {'role': 'assistant', 'content': '알겠습니다.'},
    ]
    assert streaming._title_exchange_for_unresolved_title(messages) == (
        '실제로 부탁하고 싶은 작업은 이거야',
        '알겠습니다.',
    )


def test_internal_rows_never_become_the_opening_request():
    for row in (
        '[IMPORTANT: Background process proc_1 completed (exit_code=0).]',
        '[ASYNC DELEGATION BATCH COMPLETE — deleg_1]\nresults below',
        '[OUT-OF-BAND USER MESSAGE — steer]\nuse the local branch',
    ):
        assert streaming._title_is_internal_user_text(row) is True, row
        assert streaming._title_exchange_for_unresolved_title(
            [{'role': 'user', 'content': row}, {'role': 'assistant', 'content': 'ok'}]
        ) == ('', '')


# --- prompt wiring ----------------------------------------------------------


def test_prompt_carries_samples_as_context_and_forbids_last_request_titles():
    qa, prompts = streaming._title_prompts(
        'Fix the sidebar title controls', 'Done.', None, ['계속', '비슷한 이슈도 찾아줘']
    )
    assert 'Later requests in this same session (context only' in qa
    assert '- 계속' in qa
    assert '- 비슷한 이슈도 찾아줘' in qa
    assert "Name the session's overall topic; never title it after a later refining request." in prompts[0]


def test_prompt_without_samples_keeps_the_original_shape():
    qa, prompts = streaming._title_prompts('Fix the sidebar title controls', 'Done.')
    assert qa == (
        'User question:\nFix the sidebar title controls\n\n'
        'Assistant answer:\nDone.'
    )
    assert 'Later requests' not in qa
    # The instruction line is unconditional, so the model never titles a
    # session after a refining request even when no samples are attached.
    assert "never title it after a later refining request" in prompts[0]


# --- manual regeneration wiring ---------------------------------------------


class _ProfileEnv:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def test_manual_regeneration_passes_context_samples(monkeypatch):
    captured = {}

    def _fake_aux(user_text, assistant_text, **kwargs):
        captured['user_text'] = user_text
        captured['assistant_text'] = assistant_text
        captured['recent_user_texts'] = kwargs.get('recent_user_texts')
        return 'Generated Title', 'llm_aux', ''

    monkeypatch.setattr(profiles_api, 'profile_env_for_background_worker', lambda *a, **k: _ProfileEnv())
    monkeypatch.setattr(streaming, '_aux_title_generation_enabled', lambda: True)
    monkeypatch.setattr(streaming, '_generate_llm_session_title_via_aux', _fake_aux)

    session = MagicMock()
    session.session_id = 'title-scope'
    session.messages = [
        {'role': 'user', 'content': '이거 좀 봐줘'},
        {'role': 'assistant', 'content': '무엇을 도와드릴까요?'},
        {'role': 'user', 'content': 'WebUI 제목 생성 버그를 고쳐줘'},
        {'role': 'assistant', 'content': '확인하겠습니다.'},
    ]

    title, status, _raw = streaming.generate_session_title_for_session(session)
    assert (title, status) == ('Generated Title', 'llm_aux')
    assert captured['user_text'] == '이거 좀 봐줘'
    assert captured['assistant_text'] == '무엇을 도와드릴까요?'
    assert captured['recent_user_texts'] == ['WebUI 제목 생성 버그를 고쳐줘']
