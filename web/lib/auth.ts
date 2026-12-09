/**
 * Sign-in for the hospital login screens.
 *
 * The API has NO authentication yet: no accounts, no sign-in endpoint, no per-hospital
 * data separation. So `signIn` reports "unavailable" and sends the credentials nowhere.
 * When the backend gets an endpoint, call it here and map its answers: 401 to
 * "invalid", 403 to "unauthorized", success to "success". Real hospital isolation also
 * needs backend authorization and tenant-level data separation.
 */
export type SignInStatus = "success" | "invalid" | "unauthorized" | "unavailable"

export interface SignInRequest {
  hospitalId: string
  userId: string
  password: string
  remember: boolean
}

export interface SignInResult {
  status: SignInStatus
}

export async function signIn(request: SignInRequest): Promise<SignInResult> {
  void request // never logged, never sent: there is nowhere to send it yet
  return { status: "unavailable" }
}

/** The form's own checks, before anything is sent. */
export function checkSignIn(values: { userId: string; password: string }) {
  const errors: { userId?: string; password?: string } = {}
  if (!values.userId.trim()) errors.userId = "Enter your email or user ID"
  if (!values.password) errors.password = "Enter your password"
  return errors
}
