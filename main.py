
from mood_detection import predict_mood
from chatbot import generate_chatbot_response

# ==========================================
# DISPLAY HEADER
# ==========================================

def display_header():

    print("\n========================================")
    print("   DEEP LEARNING BASED MOOD DETECTION")
    print("========================================")

    print("LSTM Mood Prediction + Gemini AI Check")

    print("----------------------------------------")
    print("Available moods:")
    print("Happy | Sad | Angry | Fear | Neutral")
    print("----------------------------------------")

    print("Enter 'exit' to close the application.")


# ==========================================
# PROCESS USER MESSAGE
# ==========================================

def process_message(message):

    try:

        # STEP 1: LSTM MOOD PREDICTION

        lstm_mood, confidence, probabilities = predict_mood(message)


        # STEP 2: GEMINI CHECKS THE MOOD AND SUGGESTS REPLIES

        gemini_mood, result = generate_chatbot_response(message)

        print("\n========== MOOD DETECTION ==========")

        if gemini_mood:
            print("Mood:", gemini_mood)
            print(f"(LSTM model guessed {lstm_mood}, {confidence:.0f}%)")

        # Without Gemini we only have the LSTM. Below 50% it is unsure.
        elif confidence < 50:
            print(f"Mood: Not sure (LSTM guess: {lstm_mood}, {confidence:.0f}%)")

        else:
            print(f"Mood: {lstm_mood} (LSTM only, {confidence:.0f}%)")

        print("\nLSTM mood probabilities:")

        for mood_name, probability in probabilities.items():

            print(f"{mood_name}: {probability}%")

        print("\n========== GEMINI ANALYSIS ==========")

        print(result)

        print("=====================================")


    except ValueError as error:

        print("\nInput Error:", error)

    except Exception as error:

        print("\nAn unexpected error occurred:", error)


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    display_header()

    while True:

        try:

            message = input("\nEnter a message: ").strip()

            if message.lower() == "exit":

                print("\nThank you for using Mood Detection System!")

                break

            if not message:

                print("Error: Message cannot be empty.")

                continue

            process_message(message)

        except KeyboardInterrupt:

            print("\n\nApplication stopped by user.")

            break

        except Exception as error:

            print("\nApplication Error:", error)


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    main()
