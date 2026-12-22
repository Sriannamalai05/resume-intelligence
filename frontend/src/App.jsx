import { Fragment, useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  ArrowUp,
  BriefcaseBusiness,
  BookmarkPlus,
  Check,
  ChevronDown,
  Clock3,
  CircleHelp,
  Download,
  Eye,
  FileSearch2,
  GraduationCap,
  History,
  LoaderCircle,
  Menu,
  MessageSquareText,
  Plus,
  RefreshCw,
  Search,
  Settings2,
  Sparkles,
  Trash2,
  Upload,
  UsersRound,
  X,
} from 'lucide-react'

const API_BASE = ''

const RESUME_ACTION_FORMS = [
  'give', 'gave', 'giving', 'send', 'sent', 'sending',
  'download', 'downloaded', 'downloading', 'open', 'opened', 'opening',
  'show', 'showed', 'showing', 'share', 'shared', 'sharing',
  'view', 'viewed', 'viewing', 'see', 'seeing', 'seen', 'saw',
  'watch', 'watched', 'watching', 'get', 'got', 'getting',
  'fetch', 'fetching', 'retrieve', 'retrieved', 'retrieving',
  'attach', 'attached', 'attaching', 'provide', 'provided', 'providing',
]

function editDistanceAtMostOne(left, right) {
  if (left === right) return true
  if (Math.abs(left.length - right.length) > 1) return false
  let i = 0
  let j = 0
  let edits = 0
  while (i < left.length && j < right.length) {
    if (left[i] === right[j]) { i += 1; j += 1; continue }
    edits += 1
    if (edits > 1) return false
    if (left.length === right.length && left[i] === right[j + 1] && left[i + 1] === right[j]) {
      i += 2
      j += 2
    } else if (left.length > right.length) i += 1
    else if (right.length > left.length) j += 1
    else { i += 1; j += 1 }
  }
  if (i < left.length || j < right.length) edits += 1
  return edits <= 1
}

function hasResumeAction(query) {
  const words = String(query || '').toLowerCase().match(/[a-z]+/g) || []
  return words.some((word) => RESUME_ACTION_FORMS.some((form) =>
    word === form || (word.length >= 4 && editDistanceAtMostOne(word, form))))
}

function safeGithubUrl(value) {
  try {
    const url = new URL(value)
    return url.protocol === 'https:' && url.hostname.toLowerCase() === 'github.com' && !url.username && !url.password
      ? url.href : ''
  } catch { return '' }
}

function safeLinkedInUrl(value) {
  try {
    const url = new URL(value)
    if (url.protocol !== 'https:' || !['linkedin.com', 'www.linkedin.com'].includes(url.hostname.toLowerCase()) || url.username || url.password) return ''
    const segments = url.pathname.split('/').filter(Boolean)
    const slug = (segments[1] || '').toLowerCase().replace(/[^a-z0-9]/g, '')
    const placeholders = new Set(['yourprofile', 'yourname', 'yourusername', 'username', 'linkedinprofile', 'profileurl', 'yourlinkedin', 'yourlinkedinprofile', 'example', 'sample', 'firstname', 'lastname', 'firstnamelastname', 'yourlink'])
    return segments[0]?.toLowerCase() === 'in' && placeholders.has(slug) ? '' : url.href
  } catch { return '' }
}

function requestedLinkPlatforms(query) {
  const value = String(query || '').toLowerCase()
  const platforms = []
  if (/\b(?:linkedin|linked\s*in|linkdin)\b/.test(value)) platforms.push('linkedin')
  if (/\b(?:github|git\s*hub|gitup)\b/.test(value)) platforms.push('github')
  return platforms
}

function renderInlineAssistantText(value) {
  return String(value || '').split(/(\*\*[^*\n]+?\*\*|\*[^*\n]+?\*|https?:\/\/[^\s<>{}"']+)/gi).map((part, index) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return <strong key={index}>{part.slice(2, -2)}</strong>
    }
    if (part.startsWith('*') && part.endsWith('*')) {
      return <em key={index}>{part.slice(1, -1)}</em>
    }
    const url = part.replace(/[.,;:!?)]*$/, '')
    const punctuation = part.slice(url.length)
    const safeUrl = safeLinkedInUrl(url) || safeGithubUrl(url)
    if (!safeUrl) return part
    return <Fragment key={index}><a className="chat-inline-link" href={safeUrl} target="_blank" rel="noopener noreferrer" referrerPolicy="no-referrer">{url}</a>{punctuation}</Fragment>
  })
}

function renderAssistantText(value) {
  // Some model answers put Markdown list items on one line. Split those into
  // actual list rows so the markers disappear and the content scans cleanly.
  const normalized = String(value || '')
    .replace(/:\s+\*\s+(?=\*\*|[A-Z0-9])/g, ':\n* ')
    .replace(/\s+\*\s+(?=\*\*|[A-Z0-9])/g, '\n* ')
    .replace(/\s+(\d+[.)]\s+(?=\*\*))/g, '\n$1')
  const blocks = []
  let paragraph = []
  let list = []
  const flushParagraph = () => {
    if (paragraph.length) blocks.push({ type: 'paragraph', text: paragraph.join(' ') })
    paragraph = []
  }
  const flushList = () => {
    if (list.length) blocks.push({ type: 'list', items: list })
    list = []
  }
  for (const line of normalized.split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed) {
      flushParagraph()
      flushList()
      continue
    }
    const heading = trimmed.match(/^#{1,6}\s+(.+)$/)
    if (heading) {
      flushParagraph()
      flushList()
      blocks.push({ type: 'heading', text: heading[1] })
      continue
    }
    const item = trimmed.match(/^(?:[-*+]\s+|\d+[.)]\s+)(.+)$/)
    if (item) {
      flushParagraph()
      list.push(item[1])
    } else {
      flushList()
      paragraph.push(trimmed)
    }
  }
  flushParagraph()
  flushList()
  return <>{blocks.map((block, index) => block.type === 'list'
    ? <ul key={index}>{block.items.map((item, itemIndex) => <li key={itemIndex}>{renderInlineAssistantText(item)}</li>)}</ul>
    : block.type === 'heading'
      ? <h4 className="assistant-heading" key={index}>{renderInlineAssistantText(block.text)}</h4>
      : <p key={index}>{renderInlineAssistantText(block.text)}</p>)}</>
}

function ResumeBriefTable({ title, columns, rows }) {
  return (
    <section className="resume-brief-section">
      <h4>{title}</h4>
      {rows?.length ? (
        <div className="resume-brief-table-wrap">
          <table className="resume-brief-table">
            <thead><tr>{columns.map((column) => <th key={column.key}>{column.label}</th>)}</tr></thead>
            <tbody>{rows.map((row, index) => (
              <tr key={index}>
                {columns.map((column) => {
                  const raw = row[column.key]
                  const value = Array.isArray(raw) ? raw.join(', ') : raw
                  return <td key={column.key}>{value === null || value === undefined || value === '' ? 'Not stated' : String(value)}</td>
                })}
              </tr>
            ))}</tbody>
          </table>
        </div>
      ) : <p className="resume-brief-empty">No details were extracted for this section.</p>}
    </section>
  )
}

function ResumeBriefExperience({ rows }) {
  const display = (value) => value === null || value === undefined || value === '' ? 'Not stated' : String(value)
  return (
    <section className="resume-brief-section">
      <h4>Work history</h4>
      {rows?.length ? <div className="resume-brief-experiences">{rows.map((row, index) => (
        <article className="resume-brief-experience" key={index}>
          <div className="resume-brief-experience-meta">
            <div><span>Role</span><strong>{display(row.role)}</strong></div>
            <div><span>Company</span><strong>{display(row.company)}</strong></div>
            <div><span>Dates</span><strong>{display(row.dates)}</strong></div>
            <div><span>Location</span><strong>{display(row.location)}</strong></div>
            <div><span>Confidence</span><strong>{display(row.confidence)}</strong></div>
          </div>
          {row.responsibilities && <div className="resume-brief-responsibilities"><span>Responsibilities</span><p>{row.responsibilities}</p></div>}
        </article>
      ))}</div> : <p className="resume-brief-empty">No details were extracted for this section.</p>}
    </section>
  )
}

async function readApiResponse(response) {
  const body = await response.text()
  if (!body) return {}
  try {
    return JSON.parse(body)
  } catch {
    return { detail: body }
  }
}
const suggestions = [
  { icon: UsersRound, title: 'Find candidates by skills and experience', prompt: 'Find candidates with ' },
  { icon: BriefcaseBusiness, title: 'Search by previous company', prompt: 'Find candidates who worked at ' },
  { icon: FileSearch2, title: 'Find candidates by projects', prompt: 'Find candidates with projects related to ' },
  { icon: GraduationCap, title: 'Search academic qualifications', prompt: 'Find candidates with ' },
]

function greetingReply(message) {
  const match = message.trim().match(/^(hi+|hello+|hey+)(?=$|[\s!,.?])/i)
  const word = match?.[1]?.toLowerCase() || 'hi'
  const greeting = word.startsWith('hello') ? 'Hello' : word.startsWith('hey') ? 'Hey' : word.length > 2 ? 'Hii' : 'Hi'
  return `${greeting}! How can I help you today?`
}

function App() {
  const [query, setQuery] = useState('')
  const [sent, setSent] = useState(false)
  const [messages, setMessages] = useState([])
  const [conversationId, setConversationId] = useState(null)
  const conversationIdRef = useRef(null)
  const [conversations, setConversations] = useState([])
  const [historySearch, setHistorySearch] = useState('')
  const [historyError, setHistoryError] = useState('')
  const [historyBusy, setHistoryBusy] = useState(false)
  const messageIdRef = useRef(0)
  const chatEndRef = useRef(null)
  const [menuOpen, setMenuOpen] = useState(false)
  const [activeView, setActiveView] = useState('chat')

  async function refreshConversations(search = historySearch) {
    try {
      const params = new URLSearchParams({ limit: '100' })
      if (search.trim()) params.set('q', search.trim())
      const response = await fetch(API_BASE + '/api/conversations?' + params)
      const payload = await readApiResponse(response)
      if (!response.ok) throw new Error(payload.detail || 'Could not load conversation history.')
      setConversations(payload.conversations || [])
      setHistoryError('')
    } catch (error) {
      setHistoryError(error.message || 'Conversation history is unavailable.')
    }
  }

  async function ensureConversation(firstMessage) {
    if (conversationIdRef.current) return conversationIdRef.current
    const response = await fetch(API_BASE + '/api/conversations', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: firstMessage.slice(0, 255) }),
    })
    const payload = await readApiResponse(response)
    if (!response.ok || !payload.id) throw new Error(payload.detail || 'Could not save conversation.')
    conversationIdRef.current = payload.id
    setConversationId(payload.id)
    refreshConversations()
    return payload.id
  }

  async function saveMessage(id, role, content, context = {}) {
    const response = await fetch(API_BASE + '/api/conversations/' + id + '/messages', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ role, content, context }),
    })
    const payload = await readApiResponse(response)
    if (!response.ok) throw new Error(payload.detail || 'Could not save this message.')
    return payload
  }

  async function openConversation(id) {
    setHistoryBusy(true)
    setHistoryError('')
    try {
      const response = await fetch(API_BASE + '/api/conversations/' + id)
      const payload = await readApiResponse(response)
      if (!response.ok) throw new Error(payload.detail || 'Could not open this conversation.')
      const restored = (payload.messages || []).map((item) => {
        const context = item.context || {}
        return {
          id: item.id, role: item.role, text: item.content,
          candidateResumeId: context.candidateResumeId,
          githubLinks: context.githubLinks || [],
          linkedinLinks: context.linkedinLinks || [],
          resumeBrief: context.resumeBrief || null,
          resumeBriefRequested: Boolean(context.resumeBriefRequested),
          requestedLinkPlatforms: context.requestedLinkPlatforms || [],
          resumeDownloadId: context.resumeDownloadId,
          resumeFilename: context.resumeFilename,
          candidateNotFound: Boolean(context.candidateNotFound || /could not find an indexed resume matching/i.test(item.content)),
          candidateAmbiguous: Boolean(context.candidateAmbiguous || /more than one .*resume matches/i.test(item.content)),
          results: (context.candidateResumeIds || []).map((resume_id) => ({ resume_id })),
        }
      })
      conversationIdRef.current = payload.id
      setConversationId(payload.id)
      setMessages(restored)
      setSent(restored.length > 0)
      setActiveView('chat')
      setMenuOpen(false)
    } catch (error) {
      setHistoryError(error.message || 'Could not open this conversation.')
    } finally {
      setHistoryBusy(false)
    }
  }

  function chooseSuggestion(prompt) {
    setQuery(prompt)
    document.querySelector('#message-box')?.focus()
  }

  async function submitMessage(event) {
    event.preventDefault()
    const message = query.trim()
    if (!message) return
    const isGreeting = /^(?:hi+|hello+|hey+)(?:\s+there)?[!,.?\s]*$/i.test(message)
    const userId = ++messageIdRef.current
    const replyId = ++messageIdRef.current
    setMessages((current) => [...current,
      { id: userId, role: 'user', text: message },
      { id: replyId, role: 'assistant', pending: true, isGreeting },
    ])
    setQuery('')
    setSent(true)
    let activeConversationId = conversationIdRef.current
    try {
      activeConversationId = await ensureConversation(message)
      await saveMessage(activeConversationId, 'user', message)
      refreshConversations()
    } catch (error) {
      setHistoryError(error.message || 'Could not save conversation history.')
    }
    if (isGreeting) {
      const answer = greetingReply(message)
      setMessages((current) => current.map((item) => item.id === replyId
        ? { ...item, pending: false, text: answer }
        : item))
      if (activeConversationId) {
        try { await saveMessage(activeConversationId, 'assistant', answer); refreshConversations() }
        catch (error) { setHistoryError(error.message || 'Could not save conversation history.') }
      }
      return
    }
    try {
      const asksForResume = (/\b(?:resume|cv)\b/i.test(message) && hasResumeAction(message))
        || (hasResumeAction(message) && /\b(?:it|that|this|his|her|their|my|our|mine|ours)\b/i.test(message))
      const refersToPriorCandidate = /\b(?:that|this|same|their|his|him|her|he|she|they|them|it|my|mine|our|ours|candidate's|candidates')\b/i.test(message)
      const hasExplicitResumeTarget = (() => {
        const match = /\b(?:resume|cv|profile)\b/i.exec(message)
        if (!match) return false
        let before = message.slice(0, match.index).replace(/^\s*(?:please\s+)?(?:give|send|download|open|show|share|view|get|fetch|attach|provide|summari[sz](?:e|ing))\s+(?:me\s+)?(?:the\s+)?/i, '')
        let after = message.slice(match.index + match[0].length)
          .replace(/^\s*(?:summary|brief)\b/i, '')
          .replace(/^\s*(?:for|of|named)\s+/i, '')
        const nameWords = `${before} ${after}`.split(/[^\p{L}\p{N}]+/u).filter(Boolean)
        const ignored = new Set(['give', 'send', 'download', 'open', 'show', 'share', 'view', 'get', 'fetch', 'attach', 'provide', 'summarize', 'summarise', 'me', 'the', 'a', 'an', 'for', 'of', 'named', 'resume', 'cv', 'profile', 'summary', 'brief', 'candidate', 'applicant', 'this', 'that', 'his', 'her', 'their', 'my', 'our'])
        return !refersToPriorCandidate && nameWords.some((word) => !ignored.has(word.toLowerCase()))
      })()
      // Only the immediately preceding assistant turn can supply follow-up memory.
      const previousAssistant = [...messages].reverse().find((item) => item.role === 'assistant' && !item.pending)
      const continuesResumeBrief = Boolean(previousAssistant?.resumeBriefRequested)
      const previousCandidateIds = [...new Set([
        previousAssistant?.candidateResumeId,
        ...(previousAssistant?.results || []).map((result) => result.resume_id),
      ].filter(Boolean))]
      const previousLookupFailed = Boolean(previousAssistant?.candidateNotFound || previousAssistant?.candidateAmbiguous)
      const candidateFieldIntent = /\b(?:experience|projects?|skills?|education|qualifications?|certifications?|certificates?|companies?|employers?|cgpa|gpa|marks?|job titles?|github(?:\s+(?:links?|profile|repositories?))?|repositories?)\b/i
      const normalizedNamedFieldQuery = message.trim().replace(/\s+just\s+(?:experience|projects?|skills?|education|qualifications?|certifications?|certificates?|companies?|employers?|cgpa|gpa|marks?|job titles?|github(?:\s+(?:links?|profile|repositories?))?|repositories?)[?.!,]*$/i, '')
      const nameBeforeFieldRequest = !refersToPriorCandidate
        && /^(?:please\s+)?(?:[\p{L}\p{M}][\p{L}\p{M}'-]*\s+){1,4}(?:experience|projects?|skills?|education|qualifications?|certifications?|certificates?|companies?|employers?|cgpa|gpa|marks?|job titles?|github(?:\s+(?:links?|profile|repositories?))?|repositories?)[?.!,]*$/iu.test(normalizedNamedFieldQuery)
      const fieldBeforeNameRequest = /^(?:what|which|list|show|tell(?:\s+me)?|give(?:\s+me)?)\s+(?:(?:are|is)\s+)?(?:the\s+)?(?:experience|projects?|skills?|education|qualifications?|certifications?|certificates?|companies?|employers?|cgpa|gpa|marks?|job titles?|github(?:\s+(?:links?|profile|repositories?))?|repositories?)\s+(?:(?:does|do|did|has|have|can|is|are)\s+)?[\p{L}\p{M}][\p{L}\p{M}.'-]+/iu.test(message)
      const namedCandidateFieldRequest = nameBeforeFieldRequest || fieldBeforeNameRequest
      const startsNewCandidateSearch = hasExplicitResumeTarget || namedCandidateFieldRequest
        || /\b(?:find|search|compare)\b/i.test(message)
        || /^(?:which|list|show)\s+(?:me\s+)?(?:candidates?|applicants?)\b/i.test(message)
      const asksForCandidateField = candidateFieldIntent.test(message)
        && !/[A-Za-z]{3,}/.test(message.toLowerCase().replace(/\b(?:what|about|and|the|me|his|him|her|their|he|she|they|them|it|candidate|candidates|experience|projects?|skills?|education|qualifications?|certifications?|certificates?|companies?|employers?|cgpa|gpa|marks?|job|titles?|github|git|hub|links?|repositories?|please|list|show|all|of|for|has|have|is|was|does|do)\b/g, ' ').replace(/[^a-z]/g, ''))
      const needsCandidateClarification = !startsNewCandidateSearch && (
        ((refersToPriorCandidate || asksForCandidateField) && previousCandidateIds.length !== 1)
        || (asksForCandidateField && previousLookupFailed)
      )
      if (needsCandidateClarification) {
        const answer = previousLookupFailed
          ? 'I could not identify a candidate in my previous answer. Which candidate do you mean? Please include their name so I only use that resume.'
          : previousCandidateIds.length > 1
            ? 'Which candidate do you mean? My previous answer included more than one candidate. Please include the candidate’s name so I only use that resume.'
            : 'Which candidate do you mean? Please include the candidate’s name before asking for a field like skills or experience.'
        setMessages((current) => current.map((item) => item.id === replyId
          ? { ...item, pending: false, text: answer, candidateAmbiguous: true }
          : item))
        if (activeConversationId) {
          try { await saveMessage(activeConversationId, 'assistant', answer, { candidateAmbiguous: true }); refreshConversations() }
          catch (error) { setHistoryError(error.message || 'Could not save conversation history.') }
        }
        return
      }
      const candidateResumeId = previousCandidateIds.length === 1 && !startsNewCandidateSearch
        && (refersToPriorCandidate || asksForCandidateField || asksForResume)
        ? previousCandidateIds[0]
        : undefined
      const nameOnlyReply = /^[\p{L}\p{N}][\p{L}\p{N} .'-]*$/u.test(message)
        && !candidateFieldIntent.test(message) && !asksForCandidateField && !asksForResume
        && !/\b(?:resume|cv|summary|brief|summari[sz](?:e|ing))\b/i.test(message)
      const effectiveQuery = continuesResumeBrief && nameOnlyReply
        ? `Summarize resume for ${message}`
        : namedCandidateFieldRequest ? normalizedNamedFieldQuery : message
      const response = await fetch(API_BASE + '/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: effectiveQuery, limit: 8, candidate_resume_id: candidateResumeId, conversation_id: activeConversationId }),
      })
      const payload = await readApiResponse(response)
      if (!response.ok) throw new Error(payload.detail || 'Search failed (' + response.status + ').')
      const results = payload.results || []
      const candidateCount = payload.candidate_count ?? new Set(results.map((result) => result.resume_id)).size
      const text = results.length && payload.requested_field
        ? 'Here is the ' + payload.requested_field + ' evidence I found' + (payload.candidate_resume_id ? ' for that candidate.' : '.')
        : results.length
        ? payload.single_candidate
          ? 'I found ' + results.length + ' relevant resume passage' + (results.length === 1 ? '' : 's') + ' from one candidate. Review the source evidence below; this is retrieval, not an AI-generated hiring assessment.'
          : 'I found relevant resume evidence from ' + candidateCount + ' candidate' + (candidateCount === 1 ? '' : 's') + ' across ' + results.length + ' passage' + (results.length === 1 ? '' : 's') + '. Review the source evidence below; this is retrieval, not an AI-generated hiring assessment.'
        : payload.candidate_ambiguous
          ? 'I found more than one resume matching your request. Please include the candidate’s full name so I can show only the right resume.'
          : payload.candidate_not_found
            ? 'I could not find an indexed resume matching “' + payload.requested_candidate + '”. Check the candidate name or upload and index that resume first.'
            : payload.requested_field
              ? 'I could not find ' + payload.requested_field + ' evidence' + (payload.candidate_resume_id ? ' in that candidate’s indexed resume.' : ' in the indexed resumes.')
              : 'I did not find matching passages in the indexed resumes. Upload resumes and wait until their status is Indexed, then try again.'
      const resolvedCandidateResumeId = payload.candidate_resume_id || undefined
      const resumeDownloadId = asksForResume && resolvedCandidateResumeId
        && !payload.candidate_not_found && !payload.candidate_ambiguous
        ? resolvedCandidateResumeId : undefined
      const resumeFilename = resumeDownloadId ? payload.candidate_resume_filename || undefined : undefined
      const answer = resumeDownloadId
        ? `I found the matching resume${resumeFilename ? ` (${resumeFilename})` : ''}. Download the original file below.`
        : payload.answer || text
      setMessages((current) => current.map((item) => item.id !== replyId
        ? item
        : { ...item, pending: false, text: answer, results, candidateResumeId: resolvedCandidateResumeId, resumeDownloadId, resumeFilename, githubLinks: payload.github_links || [], linkedinLinks: payload.linkedin_links || [], resumeBrief: payload.resume_brief || null, resumeBriefRequested: Boolean(payload.resume_brief_requested), requestedLinkPlatforms: requestedLinkPlatforms(message), candidateNotFound: Boolean(payload.candidate_not_found), candidateAmbiguous: Boolean(payload.candidate_ambiguous) }))
      if (activeConversationId) {
        try { await saveMessage(activeConversationId, 'assistant', answer, { candidateResumeId: resolvedCandidateResumeId, candidateResumeIds: [...new Set(results.map((result) => result.resume_id).filter(Boolean))], resumeDownloadId, resumeFilename, candidateNotFound: Boolean(payload.candidate_not_found), candidateAmbiguous: Boolean(payload.candidate_ambiguous), githubLinks: payload.github_links || [], linkedinLinks: payload.linkedin_links || [], resumeBrief: payload.resume_brief || null, resumeBriefRequested: Boolean(payload.resume_brief_requested), requestedLinkPlatforms: requestedLinkPlatforms(message) }); refreshConversations() }
        catch (error) { setHistoryError(error.message || 'Could not save conversation history.') }
      }
    } catch (error) {
      const answer = error.message || 'Could not search the local resume index.'
      setMessages((current) => current.map((item) => item.id !== replyId
        ? item
        : { ...item, pending: false, text: answer, results: [] }))
      if (activeConversationId) {
        try { await saveMessage(activeConversationId, 'assistant', answer); refreshConversations() }
        catch (saveError) { setHistoryError(saveError.message || 'Could not save conversation history.') }
      }
    }
  }

  function newConversation() {
    setActiveView('chat')
    setQuery('')
    setSent(false)
    setMessages([])
    conversationIdRef.current = null
    setConversationId(null)
    setHistoryError('')
  }

  function navigate(view) {
    setActiveView(view)
    setMenuOpen(false)
  }

  useEffect(() => { refreshConversations('') }, [])
  useEffect(() => {
    const timer = window.setTimeout(() => refreshConversations(historySearch), 180)
    return () => window.clearTimeout(timer)
  }, [historySearch])

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages])

  return (
    <div className="app-shell">
      <aside className={`sidebar ${menuOpen ? 'sidebar-open' : ''}`}>
        <div className="brand-row">
          <div className="brand-mark"><span /></div>
          <span className="brand-name">resume intelligence</span>
          <button className="icon-button mobile-close" onClick={() => setMenuOpen(false)} aria-label="Close menu"><X size={18} /></button>
        </div>
        <button className="new-chat" onClick={newConversation}><Plus size={17} /> New conversation <span>⌘ K</span></button>
        <div className="nav-label">WORKSPACE</div>
        <button className={`nav-item ${activeView === 'chat' ? 'active' : ''}`} onClick={() => navigate('chat')}><MessageSquareText size={17} /> AI Recruiter</button>
        <button className={`nav-item ${activeView === 'candidate-search' ? 'active' : ''}`} title="Search indexed resume evidence" onClick={() => navigate('candidate-search')}><UsersRound size={17} /> Candidate search</button>
        <button className={`nav-item ${activeView === 'job-match' ? 'active' : ''}`} onClick={() => navigate('job-match')}><BriefcaseBusiness size={17} /> JD match & shortlist</button>
        <button className={`nav-item ${activeView === 'uploads' ? 'active' : ''}`} onClick={() => navigate('uploads')}><FileSearch2 size={17} /> Resume uploads</button>
        <div className="nav-label history-label">RECENT CONVERSATIONS</div>
        <label className="history-search"><Search size={14} /><input aria-label="Search conversations" value={historySearch} onChange={(event) => setHistorySearch(event.target.value)} placeholder="Search conversations" /></label>
        <div className="conversation-history" aria-live="polite">
          {historyError && <div className="history-error">{historyError}</div>}
          {conversations.length ? conversations.map((item) => <button className={"history-item " + (conversationId === item.id ? 'selected' : '')} key={item.id} onClick={() => openConversation(item.id)} disabled={historyBusy} title={item.title}><MessageSquareText size={14} /><span>{item.title}</span></button>) : <div className="empty-history"><History size={16} /><span>{historySearch ? 'No matching conversations' : 'Your conversations will appear here'}</span></div>}
        </div>
        <div className="sidebar-bottom">
          <div className="plan-card"><div className="plan-icon"><Sparkles size={15} /></div><div><strong>Recruiting workspace</strong><span>Proof of concept</span></div><ChevronDown size={15} /></div>
          <button className="nav-item"><CircleHelp size={17} /> Help & feedback</button>
          <button className="nav-item"><Settings2 size={17} /> Settings</button>
          <div className="profile-row"><div className="avatar">HM</div><div className="profile-copy"><strong>HR workspace</strong><span>Local POC</span></div><button className="icon-button" aria-label="Profile menu"><ChevronDown size={15} /></button></div>
        </div>
      </aside>

      {menuOpen && <button className="scrim" aria-label="Close navigation" onClick={() => setMenuOpen(false)} />}

      <main className="main-area">
        <header className="topbar">
          <button className="icon-button menu-trigger" aria-label="Open menu" onClick={() => setMenuOpen(true)}><Menu size={19} /></button>
          <div className="breadcrumb"><span>Workspace</span><span className="crumb-separator">/</span><strong>{activeView === 'uploads' ? 'Resume uploads' : activeView === 'candidate-search' ? 'Candidate search' : activeView === 'job-match' ? 'JD match & shortlist' : 'AI Recruiter'}</strong></div>
          <div className="topbar-right"><div className="data-status"><span className="status-dot" /> Local POC</div><button className="topbar-help" aria-label="Help"><CircleHelp size={18} /></button></div>
        </header>

        <section className="chat-stage">
          <div className="portal-view" hidden={activeView !== 'job-match'}>
            <JobMatchPortal />
          </div>
          {activeView !== 'job-match' && (activeView === 'uploads' ? <UploadDashboard /> : activeView === 'candidate-search' ? <CandidateSearchPortal /> : !sent ? (
            <div className="welcome-wrap">
              <div className="welcome-eyebrow"><span className="eyebrow-line" /><Sparkles size={14} /> YOUR RECRUITING COPILOT<span className="eyebrow-line" /></div>
              <div className="welcome-mark"><div className="brand-mark large"><span /></div></div>
              <h1>Find the right people.<br /><em>With evidence.</em></h1>
              <p className="welcome-copy">Hi! I'm Resume Intelligence, your AI recruitment assistant. I can help you find candidates, explore their skills and projects, check experience and qualifications, and compare resumes against your requirements.</p>
              <div className="suggestion-heading"><span>GET STARTED</span><span>Choose a search to begin</span></div>
              <div className="suggestion-grid">
                {suggestions.map(({ icon: Icon, title, prompt }) => (
                  <button className="suggestion-card" key={title} onClick={() => chooseSuggestion(prompt)}>
                    <span className="suggestion-icon"><Icon size={17} /></span><span>{title}</span><span className="card-arrow">↗</span>
                  </button>
                ))}
              </div>
              <div className="poc-note"><span className="note-dot" /> Upload resumes to build a searchable evidence base. Candidate results appear only after a resume is indexed.</div>
            </div>
          ) : (
            <div className="conversation-start">
              {messages.map((message) => message.role === 'user' ? (
                <div className="user-message" key={message.id}><div>{message.text}</div><span className="avatar mini">HR</span></div>
              ) : (
                <div className="assistant-message" key={message.id}>
                  <div className={`assistant-avatar ${message.pending ? 'assistant-avatar-thinking' : ''}`}><Sparkles size={15} /></div>
                  {message.pending ? <div className="typing-indicator" role="status" aria-label="Resume Intelligence is typing"><span>Resume Intelligence is typing</span><i /><i /><i /></div> : (
                    <div className="response-body assistant-appear">
                      <div className="assistant-name">Resume Intelligence <span>• just now</span></div>
                      <>
                        <div className="assistant-copy">{renderAssistantText(message.text.replace(/ using BGE-M3\./gi, '.').replace(/ Only that candidate is shown\./gi, ''))}</div>
                        {message.resumeBrief && (
                          <section className="resume-brief" aria-label="Professional resume brief">
                            <div className="resume-brief-heading">
                              <h3>Resume brief — {message.resumeBrief.candidate_name}</h3>
                              {message.resumeBrief.needs_review && <span>Review recommended</span>}
                            </div>
                            <p className="resume-brief-overview">{message.resumeBrief.overview}</p>
                            <ResumeBriefTable title="Profile" columns={[{ key: 'label', label: 'Detail' }, { key: 'value', label: 'Resume information' }]} rows={message.resumeBrief.profile} />
                            <ResumeBriefExperience rows={message.resumeBrief.experience} />
                            <ResumeBriefTable title="Skills and tools" columns={[{ key: 'skill', label: 'Skill or tool' }, { key: 'category', label: 'Category' }, { key: 'confidence', label: 'Confidence' }]} rows={message.resumeBrief.skills} />
                            <ResumeBriefTable title="Projects" columns={[{ key: 'project', label: 'Project' }, { key: 'role', label: 'Role' }, { key: 'details', label: 'Details' }, { key: 'tools', label: 'Tools' }, { key: 'evidence', label: 'Resume evidence' }, { key: 'confidence', label: 'Confidence' }]} rows={message.resumeBrief.projects} />
                            <ResumeBriefTable title="Certifications" columns={[{ key: 'certificate', label: 'Certificate' }, { key: 'issuer', label: 'Issuer' }, { key: 'date', label: 'Date' }, { key: 'evidence', label: 'Resume evidence' }, { key: 'confidence', label: 'Confidence' }]} rows={message.resumeBrief.certifications} />
                            <ResumeBriefTable title="Education" columns={[{ key: 'degree', label: 'Degree or level' }, { key: 'specialization', label: 'Specialization' }, { key: 'institution', label: 'Institution' }, { key: 'university', label: 'University or board' }, { key: 'year', label: 'Year' }, { key: 'result', label: 'Result' }, { key: 'evidence', label: 'Resume evidence' }, { key: 'confidence', label: 'Confidence' }]} rows={message.resumeBrief.education} />
                            {message.resumeBrief.extraction_flags?.length > 0 && <p className="resume-brief-warning">Extraction notes: {message.resumeBrief.extraction_flags.join(', ')}</p>}
                            <p className="resume-brief-footnote">Built from extracted resume data. Resume evidence is shown where structured fields could not be extracted; blank values mean the source did not provide a verified field value.</p>
                          </section>
                        )}
                        {message.resumeDownloadId && (
                          <div className="chat-resume-actions">
                            <a className="chat-resume-download" href={API_BASE + '/api/candidates/' + encodeURIComponent(message.resumeDownloadId) + '/resume'} target="_blank" rel="noopener noreferrer"><Eye size={15} /> View resume</a>
                            <a className="chat-resume-download" href={API_BASE + '/api/candidates/' + encodeURIComponent(message.resumeDownloadId) + '/resume?download=true'} download><Download size={15} /> Download original resume</a>
                          </div>
                        )}
                        {message.requestedLinkPlatforms?.includes('github') && message.githubLinks?.length > 0 && (
                          <div className="chat-github-links" aria-label="GitHub links found in resume">
                            <strong>GitHub links from resume</strong>
                            {message.githubLinks.map((item, index) => {
                              const url = safeGithubUrl(item.url)
                              if (!url) return null
                              const path = new URL(url).pathname.split('/').filter(Boolean)
                              const label = path.length > 1
                                ? `Open GitHub project: ${path[1]}`
                                : `Open ${item.candidate_name || 'candidate'}'s GitHub profile`
                              return <a key={item.resume_id + url + index} href={url} target="_blank" rel="noopener noreferrer" referrerPolicy="no-referrer">{label} <span aria-hidden="true">↗</span></a>
                            })}
                          </div>
                        )}
                        {message.requestedLinkPlatforms?.includes('linkedin') && message.linkedinLinks?.length > 0 && (
                          <div className="chat-github-links" aria-label="LinkedIn links found in resume">
                            <strong>LinkedIn links from resume</strong>
                            {message.linkedinLinks.map((item, index) => {
                              const url = safeLinkedInUrl(item.url)
                              return url ? <a key={item.resume_id + url + index} href={url} target="_blank" rel="noopener noreferrer" referrerPolicy="no-referrer">Open {item.candidate_name || 'candidate'} on LinkedIn <span aria-hidden="true">↗</span></a> : null
                            })}
                          </div>
                        )}
                      </>
                    </div>
                  )}
                </div>
              ))}
              <div ref={chatEndRef} />
            </div>
          ))}
        </section>

        {activeView === 'chat' && <footer className="composer-area">
          <form className="composer" onSubmit={submitMessage}>
            <textarea id="message-box" value={query} onChange={(event) => setQuery(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); submitMessage(event) } }} placeholder="Ask about candidates, skills, experience, or projects…" rows={1} />
            <div className="composer-bottom"><div className="composer-hint"><span className="keyboard-hint">↵</span> to send <span className="hint-divider">·</span> <span>Shift + ↵ for new line</span></div><button className="send-button" type="submit" disabled={!query.trim()} aria-label="Send message"><ArrowUp size={18} /></button></div>
          </form>
          <div className="disclaimer">Resume Intelligence uses resume evidence to support HR decisions. Final hiring decisions stay with your team.</div>
        </footer>}
      </main>
    </div>
  )
}

function compareRecommendation(candidates) {
  if (candidates.length < 2) {
    return {
      title: 'Select at least two candidates',
      detail: 'Choose another candidate to compare their documented match against the same job criteria.',
      confidence: 'Not available',
    }
  }
  const ranked = [...candidates].sort((left, right) => right.score - left.score)
  const leader = ranked[0]
  if (!leader.score) {
    return {
      title: 'No clear recommendation from the available resume text',
      detail: 'None of the selected resumes contains enough matching text for the detected job criteria. Check extraction and review the original resumes.',
      confidence: 'Low',
    }
  }
  const tied = ranked.filter((candidate) => candidate.score === leader.score)
  if (tied.length > 1) {
    return {
      title: 'Top candidates are tied',
      detail: tied.map((candidate) => candidate.candidate_name).join(', ') + ' share the highest text match (' + leader.score + '%). Review their evidence and gaps before deciding.',
      confidence: 'Low',
    }
  }
  const margin = leader.score - (ranked[1]?.score || 0)
  const hasExtractionWarnings = Boolean(leader.uncertainties?.length)
  const confidence = hasExtractionWarnings ? 'Low' : margin >= 15 ? 'High' : 'Moderate'
  return {
    title: leader.candidate_name + ' has the strongest documented match',
    detail: 'Their resume has a ' + leader.score + '% weighted text match, with ' + (leader.criteria_counts?.matched ?? leader.matched_requirements.length) + ' criteria strongly supported and ' + (leader.criteria_counts?.partial ?? 0) + ' partially supported. This recommendation uses only the extracted resume text and selected candidates.',
    confidence,
    candidateId: leader.resume_id,
  }
}

function JobMatchPortal() {
  const [jobTitle, setJobTitle] = useState('')
  const [jobDescription, setJobDescription] = useState('')
  const [results, setResults] = useState([])
  const [requirements, setRequirements] = useState([])
  const [shortlistId, setShortlistId] = useState('')
  const [shortlist, setShortlist] = useState([])
  const [selectedIds, setSelectedIds] = useState([])
  const [loading, setLoading] = useState(false)
  const [savingId, setSavingId] = useState('')
  const [error, setError] = useState('')
  const [note, setNote] = useState('')

  async function refreshShortlist() {
    try {
      const response = await fetch(API_BASE + '/api/job-matches/shortlist')
      const payload = await readApiResponse(response)
      if (!response.ok) throw new Error(payload.detail || 'Could not load the saved shortlist.')
      setShortlist(payload.shortlist || [])
    } catch (issue) {
      setError(issue.message || 'Could not load the saved shortlist.')
    }
  }

  useEffect(() => { refreshShortlist() }, [])

  function startNewJobDescription() {
    setJobTitle('')
    setJobDescription('')
    setResults([])
    setRequirements([])
    setShortlistId('')
    setSelectedIds([])
    setError('')
    setNote('')
  }

  async function matchCandidates(event) {
    event.preventDefault()
    setLoading(true)
    setError('')
    setNote('')
    setSelectedIds([])
    try {
      const response = await fetch(API_BASE + '/api/job-matches', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job_title: jobTitle.trim() || 'Untitled role', job_description: jobDescription }),
      })
      const payload = await readApiResponse(response)
      if (!response.ok) throw new Error(payload.detail || 'Could not match candidates (' + response.status + ').')
      setResults(payload.results || [])
      setRequirements(payload.requirements || [])
      setShortlistId(payload.shortlist_id || '')
      if (!(payload.results || []).length) setNote('No indexed resumes are ready to compare yet. Wait for resume processing to finish, then try again.')
      else setNote(payload.scoring_note || '')
    } catch (issue) {
      setResults([])
      setError(issue.message || 'Could not match the job description.')
    } finally {
      setLoading(false)
    }
  }

  async function saveCandidate(candidate) {
    setSavingId(candidate.resume_id)
    setError('')
    try {
      const response = await fetch(API_BASE + '/api/job-matches/shortlist', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ shortlist_id: shortlistId, job_title: jobTitle.trim() || 'Untitled role', job_description: jobDescription, resume_id: candidate.resume_id }),
      })
      const payload = await readApiResponse(response)
      if (!response.ok) throw new Error(payload.detail || 'Could not save this candidate.')
      setNote(candidate.candidate_name + ' saved to the shortlist.')
      await refreshShortlist()
    } catch (issue) {
      setError(issue.message || 'Could not save this candidate.')
    } finally {
      setSavingId('')
    }
  }

  async function removeCandidate(entry) {
    try {
      const response = await fetch(API_BASE + '/api/job-matches/shortlist/' + encodeURIComponent(entry.id), { method: 'DELETE' })
      const payload = await readApiResponse(response)
      if (!response.ok) throw new Error(payload.detail || 'Could not remove this candidate.')
      await refreshShortlist()
    } catch (issue) {
      setError(issue.message || 'Could not remove this candidate.')
    }
  }

  function toggleCompare(id) {
    setSelectedIds((current) => current.includes(id) ? current.filter((item) => item !== id) : current.length < 4 ? [...current, id] : current)
  }

  const compared = results.filter((candidate) => selectedIds.includes(candidate.resume_id))
  const recommendation = compareRecommendation(compared)

  return (
    <div className="job-match-page">
      <div className="candidate-directory-heading">
        <div><div className="section-kicker">JOB DESCRIPTION MATCH</div><h1>Match & shortlist candidates</h1><p className="candidate-search-intro">Compare indexed resumes against role requirements and review the supporting evidence.</p></div>
        <button type="button" className="refresh-button" onClick={startNewJobDescription} disabled={loading} title="Clear the current job description and match results; keep the saved shortlist"><Plus size={14} /> New JD</button>
      </div>
      <div className="privacy-callout"><AlertCircle size={16} /><span>Use the match score as a review aid. It measures text overlap with the job criteria, not candidate quality or hiring suitability.</span></div>
      {error && <div className="upload-alert error"><AlertCircle size={16} />{error}</div>}
      <form className="job-match-form" onSubmit={matchCandidates}>
        <label>Job title<input value={jobTitle} onChange={(event) => setJobTitle(event.target.value)} maxLength={255} placeholder="e.g. Backend Engineer" /></label>
        <label>Job description<textarea value={jobDescription} onChange={(event) => setJobDescription(event.target.value)} minLength={30} maxLength={20000} required placeholder="Paste the job description, including required and preferred qualifications…" rows={8} /></label>
        <div className="job-match-form-footer"><span>Requirements are detected from the description; review each result’s evidence and gaps.</span><button className="candidate-search-submit" disabled={loading || jobDescription.trim().length < 30}>{loading ? <><LoaderCircle size={14} className="spin" /> Matching…</> : <><Search size={14} /> Match candidates</>}</button></div>
      </form>
      {note && <div className="job-match-note">{note}</div>}
      {requirements.length > 0 && <div className="job-requirement-list"><strong>Detected criteria</strong><div>{requirements.map((item, index) => <span key={index} className={item.importance}>{item.text} <small>{item.importance}</small></span>)}</div></div>}
      {results.length > 0 && <>
        <div className="job-results-heading"><strong>{results.length} indexed candidate{results.length === 1 ? '' : 's'} ranked</strong><span>Select up to four to compare</span></div>
        {compared.length > 0 && <section className="job-compare">
          <div className="job-compare-heading"><h2>Candidate comparison</h2><span>{compared.length} selected</span></div>
          <div className="job-recommendation">
            <div><span>RESUME INTELLIGENCE RECOMMENDATION</span><strong>{recommendation.title}</strong><p>{recommendation.detail}</p></div>
            <b>Confidence: {recommendation.confidence}</b>
          </div>
          <div className="comparison-summary-grid">{compared.map((candidate) => {
            const matchedCount = candidate.criteria_counts?.matched ?? candidate.matched_requirements.length
            const partialCount = candidate.criteria_counts?.partial ?? candidate.partial_requirements?.length ?? 0
            const missingCount = candidate.criteria_counts?.not_found ?? candidate.not_found_requirements?.length ?? candidate.missing_requirements.length
            const score = Math.max(0, Math.min(100, Number(candidate.score) || 0))
            const role = candidate.profile?.roles?.split(';')[0]?.trim() || 'Role not stated'
            const isRecommended = recommendation.candidateId === candidate.resume_id
            return <article className={'comparison-summary-card' + (isRecommended ? ' is-recommended' : '')} key={candidate.resume_id}>
              <div className="comparison-avatar"><UsersRound size={20} /></div>
              <strong>{candidate.candidate_name}</strong><span className="comparison-role">{role}</span>
              <b className="comparison-score">{score}%</b><span className="comparison-score-label">JD match score</span>
              <div className="comparison-progress" role="progressbar" aria-valuenow={score} aria-valuemin={0} aria-valuemax={100}><span style={{ width: score + '%' }} /></div>
              <dl><div><dt>Experience</dt><dd>{candidate.profile?.experience || 'Not stated in resume'}</dd></div><div><dt>Criteria matched</dt><dd>{matchedCount}/{requirements.length}</dd></div><div><dt>Partial evidence</dt><dd>{partialCount}</dd></div><div><dt>Not found</dt><dd>{missingCount}</dd></div></dl>
              <span className={'comparison-verdict' + (isRecommended ? ' recommended' : '')}>{isRecommended ? 'Recommended for review' : 'Compare evidence'}</span>
            </article>
          })}</div>
          <section className="criteria-matrix"><div className="criteria-matrix-heading"><h3>Skill & requirement comparison</h3><span>Based on text found in each resume</span></div><div className="criteria-matrix-scroll"><table><thead><tr><th scope="col">JD criterion</th>{compared.map((candidate) => <th scope="col" key={candidate.resume_id}>{candidate.candidate_name}</th>)}</tr></thead><tbody>{requirements.map((criterion, index) => <tr key={index}><th scope="row">{criterion.text}<small>{criterion.importance}</small></th>{compared.map((candidate) => {
            const item = [...candidate.matched_requirements, ...candidate.missing_requirements].find((entry) => entry.text === criterion.text)
            const status = item?.status || (item?.coverage >= 0.65 ? 'matched' : item?.coverage > 0 ? 'partial' : 'not_found')
            const label = status === 'matched' ? 'Found' : status === 'partial' ? 'Partial' : 'Not found'
            const Icon = status === 'matched' ? Check : status === 'partial' ? CircleHelp : X
            return <td key={candidate.resume_id}><span className={'criteria-status ' + status}><Icon size={16} aria-hidden="true" /><small>{label}</small></span>{item?.evidence && <small className="criteria-evidence" title={item.evidence}>“{item.evidence}”</small>}</td>
          })}</tr>)}</tbody></table></div></section>
          <div className="job-compare-grid">{compared.map((candidate) => <article key={candidate.resume_id} className={recommendation.candidateId === candidate.resume_id ? 'recommended-candidate' : ''}>
            <strong>{candidate.candidate_name}</strong>
            <span className="job-score">{candidate.score}%<small>weighted text match</small></span>
            <b>Advantages · supported criteria</b>
            {candidate.matched_requirements.length ? <ul>{candidate.matched_requirements.map((item, index) => <li key={index}><span>{item.text}</span>{item.evidence && <em>Resume: “{item.evidence}”</em>}</li>)}</ul> : <p>No criteria are strongly supported in the extracted text.</p>}
            <b>Disadvantages · requirements not evidenced</b>
            {candidate.missing_requirements.length ? <ul>{candidate.missing_requirements.map((item, index) => <li key={index}><span>{item.text}</span><em>{item.reason || (item.coverage > 0 ? 'Partial resume evidence.' : 'Not found in extracted resume text.')}</em>{item.evidence && <em>Resume: “{item.evidence}”</em>}</li>)}</ul> : <p>No gaps among the detected criteria.</p>}
            {candidate.uncertainties?.length > 0 && <div className="job-uncertainties"><AlertCircle size={14} /><span>{candidate.uncertainties.join(' ')}</span></div>}
          </article>)}</div>
          <p className="job-compare-footnote">A gap means the information was not found in the extracted resume; it does not prove the candidate lacks that qualification. The score is a text-matching aid, not a hiring decision.</p>
        </section>}
        <div className="job-match-results">{results.map((candidate) => <article className="job-match-card" key={candidate.resume_id}>
          <div className="job-match-card-header"><div><strong>{candidate.candidate_name}</strong><span>{candidate.filename}</span></div><div className="job-score">{candidate.score}%<small>criteria coverage</small></div></div>
          <div className="job-match-actions"><label><input type="checkbox" checked={selectedIds.includes(candidate.resume_id)} onChange={() => toggleCompare(candidate.resume_id)} disabled={!selectedIds.includes(candidate.resume_id) && selectedIds.length >= 4} /> Compare</label><a href={API_BASE + '/api/candidates/' + encodeURIComponent(candidate.resume_id) + '/resume'} target="_blank" rel="noopener noreferrer"><Eye size={14} /> View resume</a><button onClick={() => saveCandidate(candidate)} disabled={savingId === candidate.resume_id}><BookmarkPlus size={14} /> {savingId === candidate.resume_id ? 'Saving…' : 'Save shortlist'}</button></div>
          <div className="job-match-columns"><div><b>Evidence found ({candidate.matched_requirements.length})</b>{candidate.matched_requirements.length ? <ul>{candidate.matched_requirements.map((item, index) => <li key={index}><span>{item.text}</span>{item.coverage < 1 && <em>Partial match</em>}</li>)}</ul> : <p>No clear requirement matches found in extracted text.</p>}</div><div><b>Missing or unclear ({candidate.missing_requirements.length})</b>{candidate.missing_requirements.length ? <ul>{candidate.missing_requirements.map((item, index) => <li key={index}><span>{item.text}</span>{item.coverage > 0 && <em>Partial evidence</em>}</li>)}</ul> : <p>No gaps found among detected criteria.</p>}</div></div>
          {candidate.evidence.length > 0 && <details className="job-evidence"><summary>Resume evidence snippets</summary>{candidate.evidence.slice(0, 8).map((item, index) => <p key={index}><strong>{item.requirement}</strong><span>{item.text}</span></p>)}</details>}
          {candidate.uncertainties.length > 0 && <div className="job-uncertainties"><AlertCircle size={14} /><span>{candidate.uncertainties.join(' ')}</span></div>}
        </article>)}</div>
      </>}
      <section className="saved-shortlist"><div className="job-compare-heading"><h2>Saved shortlist</h2><button className="refresh-button" onClick={refreshShortlist}><RefreshCw size={13} /> Refresh</button></div>{shortlist.length ? <div className="saved-shortlist-list">{shortlist.map((entry) => <article key={entry.id}><div><strong>{entry.candidate_name}</strong><span>{entry.job_title} · {entry.filename}</span></div><b>{entry.score}%</b><a href={API_BASE + '/api/candidates/' + encodeURIComponent(entry.resume_id) + '/resume'} target="_blank" rel="noopener noreferrer" aria-label={'View resume for ' + entry.candidate_name}><Eye size={15} /></a><button onClick={() => removeCandidate(entry)} aria-label={'Remove ' + entry.candidate_name + ' from shortlist'}><X size={15} /></button></article>)}</div> : <p>No candidates saved yet. Run a match and save candidates here for follow-up.</p>}</section>
    </div>
  )
}

function CandidateSearchPortal() {
  const [candidates, setCandidates] = useState([])
  const [total, setTotal] = useState(0)
  const [filter, setFilter] = useState('')
  const [selected, setSelected] = useState(null)
  const [loading, setLoading] = useState(true)
  const [profileLoading, setProfileLoading] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [deletingId, setDeletingId] = useState('')

  async function refreshCandidates() {
    setLoading(true)
    setError('')
    try {
      const response = await fetch(API_BASE + '/api/candidates?limit=100&offset=0')
      const payload = await readApiResponse(response)
      if (!response.ok) throw new Error(payload.detail || 'Could not load candidates (' + response.status + ').')
      setCandidates(payload.candidates || [])
      setTotal(payload.total || 0)
    } catch (issue) {
      setError(issue.message || 'Could not connect to the candidate directory.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { refreshCandidates() }, [])

  async function openProfile(candidate) {
    setProfileLoading(true)
    setSelected({ ...candidate, profile_text: '' })
    try {
      const response = await fetch(API_BASE + '/api/candidates/' + encodeURIComponent(candidate.resume_id))
      const payload = await readApiResponse(response)
      if (!response.ok) throw new Error(payload.detail || 'Could not load this candidate profile.')
      setSelected(payload)
    } catch (issue) {
      setSelected({ ...candidate, profile_error: issue.message || 'Could not load this candidate profile.' })
    } finally {
      setProfileLoading(false)
    }
  }

  async function deleteCandidate(candidate) {
    const accepted = window.confirm(`Delete ${candidate.filename} and remove its resume, extracted data, and search index? This cannot be undone.`)
    if (!accepted) return
    setDeletingId(candidate.resume_id)
    setError('')
    setNotice('')
    try {
      const response = await fetch(API_BASE + '/api/candidates/' + encodeURIComponent(candidate.resume_id), { method: 'DELETE' })
      const payload = await readApiResponse(response)
      if (!response.ok) throw new Error(payload.detail || 'Could not delete this resume.')
      setCandidates((current) => current.filter((item) => item.resume_id !== candidate.resume_id))
      setTotal((current) => Math.max(0, current - 1))
      setSelected((current) => current?.resume_id === candidate.resume_id ? null : current)
      setNotice(`${candidate.filename} was deleted.`)
    } catch (issue) {
      setError(issue.message || 'Could not delete this resume.')
    } finally {
      setDeletingId('')
    }
  }

  const visibleCandidates = candidates.filter((candidate) => {
    const text = (candidate.filename + ' ' + candidate.preview).toLowerCase()
    return text.includes(filter.trim().toLowerCase())
  })

  return (
    <div className="candidate-search-page candidate-directory-page">
      <div className="candidate-directory-heading">
        <div><div className="section-kicker">CANDIDATE DIRECTORY</div><h1>Uploaded candidates</h1><p className="candidate-search-intro">Browse uploaded resumes, check processing status, and open the extracted profile text.</p></div>
        <button className="refresh-button" onClick={refreshCandidates} disabled={loading}><RefreshCw size={14} className={loading ? 'spin' : ''} /> Refresh</button>
      </div>
      <div className="privacy-callout"><AlertCircle size={16} /><span><strong>Use anonymized sample resumes only.</strong> This POC has no authentication or private candidate access controls.</span></div>
      {error && <div className="upload-alert error"><AlertCircle size={16} />{error}</div>}
      {notice && <div className="upload-alert success">{notice}</div>}
      <div className="candidate-directory-toolbar"><label className="candidate-filter"><Search size={16} /><input value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="Filter by filename or resume text" aria-label="Filter candidates" /></label><span>{total} uploaded {total === 1 ? 'resume' : 'resumes'}</span></div>
      {loading ? <div className="candidate-directory-empty"><LoaderCircle size={19} className="spin" /><span>Loading uploaded candidates…</span></div> : visibleCandidates.length ? (
        <div className="candidate-list">{visibleCandidates.map((candidate) => (
          <article className="candidate-card" key={candidate.resume_id}>
            <div className="candidate-file-icon"><FileSearch2 size={18} /></div>
            <div className="candidate-card-copy"><strong>{candidate.filename}</strong><span>{candidate.uploaded_at ? new Date(candidate.uploaded_at).toLocaleString() : 'Upload date unavailable'} · {formatFileSize(candidate.file_size)}</span><p>{candidate.preview || (candidate.status === 'failed' ? 'Resume processing failed. Open the upload page to see the error and retry.' : 'Profile text will appear here after resume extraction.')}</p></div>
            <div className={'candidate-status ' + candidate.status}>{statusLabel(candidate.status)}</div>
            <div className="candidate-card-actions">
              <button className="candidate-profile-button" onClick={() => openProfile(candidate)}><Eye size={15} /> <span>View resume</span></button>
              <button className="candidate-delete-button" onClick={() => deleteCandidate(candidate)} disabled={deletingId === candidate.resume_id || ['queued', 'processing', 'indexing'].includes(candidate.status)} title={['queued', 'processing', 'indexing'].includes(candidate.status) ? 'Wait until processing finishes before deleting' : 'Delete candidate resume'} aria-label={'Delete ' + candidate.filename}>{deletingId === candidate.resume_id ? <LoaderCircle size={15} className="spin" /> : <Trash2 size={15} />} <span>{deletingId === candidate.resume_id ? 'Deleting…' : 'Delete'}</span></button>
            </div>
          </article>
        ))}</div>
      ) : <div className="candidate-directory-empty"><UsersRound size={20} /><strong>{filter ? 'No matching candidates' : 'No candidates uploaded yet'}</strong><span>{filter ? 'Try another filename or keyword.' : 'Upload resumes from Resume uploads; they will appear here automatically.'}</span></div>}
      <div className="candidate-search-note"><AlertCircle size={15} /><span>Profile content is extracted from the source resume. Verify the original resume; the app does not infer or generate missing details.</span></div>

      {selected && <div className="profile-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) setSelected(null) }}><section className="profile-dialog" role="dialog" aria-modal="true" aria-labelledby="candidate-profile-title"><div className="profile-dialog-header"><div><div className="section-kicker">RESUME PREVIEW</div><h2 id="candidate-profile-title">{selected.filename}</h2></div><button className="icon-button" onClick={() => setSelected(null)} aria-label="Close resume preview"><X size={19} /></button></div><div className="profile-metadata"><span className={'candidate-status ' + selected.status}>{statusLabel(selected.status)}</span><span>{selected.uploaded_at ? new Date(selected.uploaded_at).toLocaleString() : 'Upload date unavailable'}</span><span>{formatFileSize(selected.file_size)}</span><a href={API_BASE + '/api/candidates/' + encodeURIComponent(selected.resume_id) + '/resume'} target="_blank" rel="noreferrer">Open original ↗</a></div><div className="profile-content">{profileLoading ? <div className="candidate-directory-empty"><LoaderCircle size={18} className="spin" />Loading resume preview…</div> : selected.profile_error ? <div className="upload-alert error"><AlertCircle size={16} />{selected.profile_error}</div> : selected.filename?.toLowerCase().endsWith('.pdf') ? <iframe className="resume-pdf-preview" title={'Resume preview: ' + selected.filename} src={API_BASE + '/api/candidates/' + encodeURIComponent(selected.resume_id) + '/resume'} /> : selected.profile_text ? <><div className="resume-docx-note">DOCX preview uses extracted resume text. Use “Open original” to download the source document.</div><pre>{selected.profile_text}</pre></> : <div className="candidate-directory-empty"><FileSearch2 size={18} /><span>{selected.error || (selected.status === 'failed' ? 'This resume could not be extracted. Check Resume uploads for the processing error.' : 'Resume preview is not available yet. Wait for processing to finish, then refresh.')}</span></div>}</div></section></div>}
    </div>
  )
}

function formatFileSize(bytes) {
  if (!Number.isFinite(bytes)) return 'Size unavailable'
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
function UploadDashboard() {
  const inputRef = useRef(null)
  const [batchId, setBatchId] = useState(() => window.localStorage.getItem('hiremolize:last-upload-batch') || '')
  const [summary, setSummary] = useState(null)
  const [pageOffset, setPageOffset] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  async function refresh(batch = batchId, offset = pageOffset) {
    if (!batch) return
    const response = await fetch(`${API_BASE}/api/upload-batches/${batch}?limit=50&offset=${offset}`)
    const payload = await readApiResponse(response)
    if (!response.ok) throw new Error(payload.detail || `Could not load upload status (${response.status}).`)
    setSummary(payload)
  }

  useEffect(() => {
    if (batchId && !summary) refresh(batchId, 0).catch((issue) => setError(issue.message))
  }, [batchId])

  useEffect(() => {
    if (!batchId || !summary || (summary.queued + summary.processing + (summary.indexing || 0)) === 0) return undefined
    let refreshInFlight = false
    const timer = window.setInterval(() => {
      if (refreshInFlight) return
      refreshInFlight = true
      refresh()
        .catch((issue) => setError(issue.message))
        .finally(() => { refreshInFlight = false })
    }, 2200)
    return () => window.clearInterval(timer)
  }, [batchId, pageOffset, summary?.queued, summary?.processing, summary?.indexing])

  async function uploadSelected(event) {
    const selected = Array.from(event.target.files || [])
    event.target.value = ''
    if (!selected.length) return
    setBusy(true)
    setError('')
    setNotice('')
    setSummary(null)
    setPageOffset(0)
    try {
      const batchResponse = await fetch(`${API_BASE}/api/upload-batches`, { method: 'POST' })
      if (!batchResponse.ok) throw new Error(`Could not create upload batch (${batchResponse.status}). Is the API running?`)
      const { batch_id: batch } = await batchResponse.json()
      setBatchId(batch)
      window.localStorage.setItem('hiremolize:last-upload-batch', batch)
      const outcome = { accepted: 0, duplicates: [], rejected: [], queueErrors: 0 }
      for (let offset = 0; offset < selected.length; offset += 50) {
        const form = new FormData()
        selected.slice(offset, offset + 50).forEach((file) => form.append('files', file))
        const response = await fetch(`${API_BASE}/api/upload-batches/${batch}/files`, { method: 'POST', body: form })
        if (!response.ok) throw new Error(`Upload batch stopped at file ${Math.min(offset + 1, selected.length)} (${response.status}).`)
        const result = await response.json()
        outcome.accepted += (result.accepted || []).length
        outcome.duplicates.push(...(result.duplicate_matches || (result.duplicates || []).map((filename) => ({ filename, existing_filename: 'an existing resume with identical file contents' }))))
        outcome.rejected.push(...(result.rejected || []))
        outcome.queueErrors += (result.queue_errors || []).length
      }
      await refresh(batch, 0)
      const messages = []
      messages.push(outcome.accepted ? `Queued ${outcome.accepted} new resume${outcome.accepted === 1 ? '' : 's'} for processing.` : 'No new resumes were queued.')
      if (outcome.duplicates.length) messages.push(`Duplicates: ${outcome.duplicates.map((item) => `${item.filename} matches ${item.existing_filename}`).join('; ')}.`)
      if (outcome.rejected.length) messages.push(`Rejected: ${outcome.rejected.map((item) => `${item.filename}: ${item.reason}`).join('; ')}.`)
      if (outcome.queueErrors) messages.push(`${outcome.queueErrors} file${outcome.queueErrors === 1 ? '' : 's'} could not be queued. Check the worker.`)
      setNotice(messages.join(' '))
    } catch (issue) {
      setError(issue.message || 'Upload failed. Check the API and worker, then try again.')
    } finally {
      setBusy(false)
    }
  }

  async function retry(resumeId) {
    try {
      const response = await fetch(`${API_BASE}/api/upload-batches/${batchId}/files/${resumeId}/retry`, { method: 'POST' })
      if (!response.ok) throw new Error(`Could not retry this file (${response.status}).`)
      await refresh()
    } catch (issue) {
      setError(issue.message)
    }
  }

  return (
    <div className="upload-page">
      <div className="upload-heading"><div><div className="section-kicker">RESUME WORKSPACE</div><h2>Upload resumes</h2><p>Process resumes in the background and track each file. PDF, DOC, DOCX, ODT, RTF, TXT, Markdown, and HTML resumes up to 15 MB are accepted. Scanned PDFs are flagged because OCR is not enabled.</p></div><button className="upload-button" onClick={() => inputRef.current?.click()} disabled={busy}><Upload size={16} /> {busy ? 'Uploading…' : 'Choose files'}</button><input ref={inputRef} type="file" accept=".pdf,.doc,.docx,.odt,.rtf,.txt,.md,.html,.htm,application/pdf,application/msword,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,text/rtf,text/html" multiple hidden onChange={uploadSelected} /></div>
      <div className="privacy-callout"><AlertCircle size={17} /><span><strong>Use anonymized sample resumes only.</strong> Authentication, tenant isolation, private object storage, and retention controls are not implemented in this POC yet.</span></div>
      {error && <div className="upload-alert error"><AlertCircle size={16} />{error}</div>}
      {notice && <div className="upload-alert success"><Check size={16} />{notice}</div>}
      {summary ? <>
        <div className="upload-stats">
          <Stat icon={FileSearch2} label="Files received" value={summary.total_received} />
          <Stat icon={Check} label="Indexed for search" value={summary.indexed} tone="green" />
          <Stat icon={LoaderCircle} label="In progress" value={summary.queued + summary.processing + (summary.indexing || 0)} tone="purple" />
          <Stat icon={AlertCircle} label="Failed" value={summary.failed} tone={summary.failed ? 'red' : ''} />
          <Stat icon={AlertCircle} label="Needs review" value={summary.needs_review} tone={summary.needs_review ? 'red' : ''} />
          <Stat icon={FileSearch2} label="Scanned PDFs" value={summary.unsupported_scanned} />
          <Stat icon={RefreshCw} label="Duplicates" value={summary.duplicates} />
        </div>
        <div className="files-panel"><div className="files-panel-head"><div><strong>Files in this batch</strong><span>{summary.accepted_files} accepted · {summary.rejected} rejected</span></div><button className="refresh-button" onClick={() => refresh().catch((issue) => setError(issue.message))}><RefreshCw size={14} /> Refresh</button></div>
          {summary.files?.length ? <div className="file-list">{summary.files.map((file) => <div className="file-row" key={file.resume_id}><div className="file-type">{file.filename.split('.').pop()?.toUpperCase() || 'FILE'}</div><div className="file-copy"><strong>{file.filename}</strong><span>{file.error || (file.needs_review ? 'Needs review · ' : '') + statusLabel(file.status)}</span></div><div className={`file-state ${file.status}`}>{file.needs_review ? 'Needs review' : statusLabel(file.status)}</div>{['failed', 'queue_error', 'extracted'].includes(file.status) && <button className="retry-button" onClick={() => retry(file.resume_id)}>{file.status === 'extracted' ? 'Index now' : 'Retry'}</button>}</div>)}</div> : <div className="files-empty"><FileSearch2 size={20} /><span>Files will appear here after upload.</span></div>}
          {summary.accepted_files > 50 && <div className="pagination-controls"><span>Showing {summary.offset + 1}–{Math.min(summary.offset + summary.files.length, summary.accepted_files)} of {summary.accepted_files} accepted files</span><div><button disabled={summary.offset === 0} onClick={() => { const next = Math.max(0, summary.offset - 50); setPageOffset(next); refresh(batchId, next).catch((issue) => setError(issue.message)) }}>Previous</button><button disabled={summary.offset + 50 >= summary.accepted_files} onClick={() => { const next = summary.offset + 50; setPageOffset(next); refresh(batchId, next).catch((issue) => setError(issue.message)) }}>Next</button></div></div>}
        </div>
        <div className="search-readiness"><Clock3 size={16} /><span><strong>{summary.ready_for_search ? summary.ready_for_search + " resume(s) ready for search." : "No resumes indexed yet."}</strong> Search uses local BGE-M3 embeddings and returns resume evidence passages. AI-written answers are not connected yet.</span></div>
      </> : <div className="upload-empty"><div className="upload-empty-icon"><Upload size={20} /></div><strong>No upload batch yet</strong><span>Choose a small set of anonymized resumes to begin the POC.</span><button onClick={() => inputRef.current?.click()}>Select resume files <span>→</span></button></div>}
    </div>
  )
}

function Stat({ icon: Icon, label, value, tone = '' }) {
  return <div className="stat-card"><span className={`stat-icon ${tone}`}><Icon size={15} /></span><span className="stat-copy"><strong>{value ?? 0}</strong><span>{label}</span></span></div>
}

function statusLabel(status) {
  return ({ queued: 'Waiting for processing', processing: 'Extracting resume text', indexing: 'Embedding and indexing', indexed: 'Indexed · ready for search', extracted: 'Text extracted', failed: 'Processing failed', queue_error: 'Worker unavailable', unsupported_scanned: 'Scanned file · upload a digital copy' })[status] || status
}

export default App

