import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import * as auth from "@/lib/auth"
import { HOSPITALS } from "@/lib/hospitals"

import { HospitalLogin } from "./hospital-login"
import { HospitalSelect } from "./hospital-select"
import { LoginFeedback, type FeedbackState } from "./login-feedback"

const router = vi.hoisted(() => ({ push: vi.fn() }))
vi.mock("next/navigation", () => ({ useRouter: () => router }))

const hospital = HOSPITALS[0]

beforeEach(() => {
  router.push.mockReset()
  window.localStorage.clear()
})

describe("checkSignIn", () => {
  it("needs a user ID and a password, without changing its input", () => {
    const values = { userId: "  ", password: "" }
    expect(auth.checkSignIn(values)).toEqual({
      userId: "Enter your email or user ID",
      password: "Enter your password",
    })
    expect(values).toEqual({ userId: "  ", password: "" })
    expect(auth.checkSignIn({ userId: "a@b.c", password: "x" })).toEqual({})
  })
})

describe("signIn", () => {
  it("reports that sign-in is not available (the API has no authentication)", async () => {
    const fetch = vi.fn()
    vi.stubGlobal("fetch", fetch)
    const result = await auth.signIn({
      hospitalId: hospital.id,
      userId: "u",
      password: "p",
      remember: false,
    })
    expect(result).toEqual({ status: "unavailable" })
    expect(fetch).not.toHaveBeenCalled()
  })
})

describe("LoginFeedback", () => {
  it.each<[FeedbackState, RegExp]>([
    ["loading", /Signing in/],
    ["invalid", /Invalid email, user ID or password/],
    ["unauthorized", /Unauthorized access/],
    ["success", /Signed in/],
    ["unavailable", /not available yet/],
  ])("shows the %s state", (state, title) => {
    render(<LoginFeedback state={state} hospital="Demo General Hospital" />)
    expect(screen.getByRole(state === "loading" ? "status" : "alert")).toHaveTextContent(title)
  })

  it("names the hospital when access is refused", () => {
    render(<LoginFeedback state="unauthorized" hospital="Demo General Hospital" />)
    expect(screen.getByText(/access to Demo General Hospital/)).toBeInTheDocument()
  })
})

describe("HospitalSelect", () => {
  it("searches, picks a hospital and continues to its login", () => {
    render(<HospitalSelect />)
    const next = screen.getByRole("button", { name: /Continue/ })
    expect(next).toBeDisabled()
    fireEvent.change(screen.getByLabelText("Search hospitals"), { target: { value: "cancer" } })
    expect(screen.getAllByRole("radio")).toHaveLength(1)
    fireEvent.click(screen.getByRole("radio", { name: /Demo Cancer Centre/ }))
    fireEvent.click(next)
    expect(router.push).toHaveBeenCalledWith("/login/demo-cancer-centre")
    expect(window.localStorage.getItem("oncosense.hospital")).toBe("demo-cancer-centre")
  })

  it("says when nothing matches", () => {
    render(<HospitalSelect />)
    fireEvent.change(screen.getByLabelText("Search hospitals"), { target: { value: "zzz" } })
    expect(screen.getByText(/No hospital matches/)).toBeInTheDocument()
  })
})

describe("HospitalLogin", () => {
  it("is branded with the hospital", () => {
    render(<HospitalLogin hospital={hospital} />)
    expect(screen.getAllByText(hospital.name).length).toBeGreaterThan(0)
    expect(screen.getByText(/Example hospital entry/)).toBeInTheDocument()
  })

  it("checks the fields before signing in", () => {
    const signIn = vi.spyOn(auth, "signIn")
    render(<HospitalLogin hospital={hospital} />)
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
    expect(screen.getByText("Enter your email or user ID")).toBeInTheDocument()
    expect(screen.getByText("Enter your password")).toBeInTheDocument()
    expect(signIn).not.toHaveBeenCalled()
  })

  it("shows and hides the password", () => {
    render(<HospitalLogin hospital={hospital} />)
    const password = screen.getByLabelText("Password")
    expect(password).toHaveAttribute("type", "password")
    fireEvent.click(screen.getByRole("button", { name: "Show password" }))
    expect(password).toHaveAttribute("type", "text")
    fireEvent.click(screen.getByRole("button", { name: "Hide password" }))
    expect(password).toHaveAttribute("type", "password")
  })

  it("says sign-in is unavailable and does not leave the page", async () => {
    render(<HospitalLogin hospital={hospital} />)
    fireEvent.change(screen.getByLabelText("Email or user ID"), { target: { value: "u1" } })
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "secret" } })
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
    expect(await screen.findByText("Sign-in is not available yet")).toBeInTheDocument()
    expect(router.push).not.toHaveBeenCalled()
  })

  it("goes to the dashboard and keeps the hospital when sign-in succeeds", async () => {
    vi.spyOn(auth, "signIn").mockResolvedValue({ status: "success" })
    render(<HospitalLogin hospital={hospital} />)
    fireEvent.change(screen.getByLabelText("Email or user ID"), { target: { value: "u1" } })
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "secret" } })
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
    await waitFor(() => expect(router.push).toHaveBeenCalledWith("/"))
    expect(window.localStorage.getItem("oncosense.hospital")).toBe(hospital.id)
  })

  it.each([
    ["invalid" as const, /Invalid email/],
    ["unauthorized" as const, /Unauthorized/],
  ])("shows a %s answer", async (status, text) => {
    vi.spyOn(auth, "signIn").mockResolvedValue({ status })
    render(<HospitalLogin hospital={hospital} />)
    fireEvent.change(screen.getByLabelText("Email or user ID"), { target: { value: "u1" } })
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "secret" } })
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
    expect(await screen.findByText(text)).toBeInTheDocument()
    expect(router.push).not.toHaveBeenCalled()
  })
})
