from datetime import datetime, timedelta
import gspread
from gspread_formatting import *
from google.oauth2.service_account import Credentials
import os
from googleapiclient.discovery import build

class PushupSchedule:
    def __init__(self, initial_pushups):
        """
        Initialize the pushup schedule generator
        
        Args:
            initial_pushups (int): Number of pushups user can currently do in one set
        """
        self.initial_pushups = initial_pushups
        self.workout_days = [0, 2, 4]  # Monday (0), Wednesday (2), Friday (4)
        
    def generate_schedule(self, start_date, end_date):
        """
        Generate a progressive pushup schedule between two dates
        
        Args:
            start_date (datetime): Start date of the schedule
            end_date (datetime): End date of the schedule
            
        Returns:
            dict: Schedule with daily pushup sets
        """
        schedule = {}
        current_date = start_date
        total_weeks = ((end_date - start_date).days + 1) // 7
        
        while current_date <= end_date:
            # Calculate which week we're in (0-based)
            week_number = ((current_date - start_date).days) // 7
            
            # Increase pushups by 20% each week
            weekly_pushups = int(self.initial_pushups * (1 + (0.2 * week_number)))
            
            # Check if it's a workout day
            day_of_week = current_date.weekday()
            
            if day_of_week in self.workout_days:
                # Create 3 sets with varying reps
                sets = [
                    int(weekly_pushups * 0.8),  # First set at 80%
                    weekly_pushups,             # Second set at 100%
                    int(weekly_pushups * 0.6)   # Third set at 60%
                ]
                schedule[current_date.strftime('%Y-%m-%d')] = sets
                
            current_date += timedelta(days=1)
                    
        return schedule

def print_schedule(schedule):
    """
    Print the pushup schedule in a readable format
    
    Args:
        schedule (dict): The generated pushup schedule
    """
    current_week = None
    
    for date_str, sets in schedule.items():
        date = datetime.strptime(date_str, '%Y-%m-%d')
        week_num = date.strftime('%U')  # Get week number
        
        if week_num != current_week:
            current_week = week_num
            print(f"\nWeek of {date_str}")
            print("-" * 50)
            
        day_name = date.strftime('%A')
        print(f"{day_name} ({date_str}): Set 1: {sets[0]} pushups, Set 2: {sets[1]} pushups, Set 3: {sets[2]} pushups")

def create_pushup_spreadsheet(initial_pushups, start_date, end_date, owner_email=None, share_with=None, credentials_path=None):
    """
    Create and configure a Google Spreadsheet for pushup tracking
    
    Args:
        initial_pushups (int): Initial pushup count
        start_date (datetime): Start date
        end_date (datetime): End date
        owner_email (str): Email address of the desired owner (your personal Google account)
        share_with (str or list, optional): Email address(es) to share the spreadsheet with
        credentials_path (str, optional): Path to service account credentials file.
    """
    # Define the required scopes
    scopes = [
        'https://www.googleapis.com/auth/spreadsheets',
        'https://www.googleapis.com/auth/drive'
    ]

    # Try to find credentials file
    if credentials_path is None:
        possible_paths = [
            'service_account.json',
            'credentials/service_account.json',
            'wag_tasks/service_account.json',
            os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
        ]
        
        for path in possible_paths:
            if path and os.path.exists(path):
                credentials_path = path
                break
        else:
            raise FileNotFoundError(
                "Could not find service account credentials file. Please provide the path "
                "using credentials_path parameter or set GOOGLE_APPLICATION_CREDENTIALS "
                "environment variable."
            )

    # Load credentials from your service account file
    try:
        credentials = Credentials.from_service_account_file(
            credentials_path,
            scopes=scopes
        )
    except Exception as e:
        raise Exception(f"Failed to load credentials from {credentials_path}: {str(e)}")

    # Create gspread client
    gc = gspread.authorize(credentials)

    # Create new spreadsheet and immediately share with owner
    spreadsheet = gc.create(f'Pushup Training Plan - {start_date.strftime("%Y-%m-%d")}')
    
    # Share with owner if provided
    if owner_email:
        try:
            spreadsheet.share(
                owner_email,
                perm_type='user',
                role='writer',
                notify=True,
                email_message="Here's your new pushup tracking spreadsheet!"
            )
            print(f"Shared spreadsheet with {owner_email}")
        except Exception as e:
            print(f"Failed to share with owner: {str(e)}")

    worksheet = spreadsheet.get_worksheet(0)

    # Set up headers
    headers = [
        ['Date', 'Day', 'Sets', 'Max', 'Total', 'Average/Set',
         'Set 1', 'Set 2', 'Set 3', 'Notes']
    ]
    worksheet.update(values=headers, range_name='A1:J1')

    # Format header row
    worksheet.format('A1:J1', {
        'textFormat': {'bold': True},
        'backgroundColor': {'red': 0.8, 'green': 0.8, 'blue': 0.8}
    })

    # Generate schedule data
    scheduler = PushupSchedule(initial_pushups)
    schedule = scheduler.generate_schedule(start_date, end_date)

    # Prepare data for spreadsheet
    rows = []
    for date_str, sets in schedule.items():
        date = datetime.strptime(date_str, '%Y-%m-%d')
        row = [
            date_str,                    # Date
            date.strftime('%A'),         # Day
            3,                          # Sets
            max(sets),                  # Max
            sum(sets),                  # Total
            f'=E{len(rows)+2}/C{len(rows)+2}',  # Average/Set formula
            sets[0],                    # Set 1
            sets[1],                    # Set 2
            sets[2],                    # Set 3
            ''                          # Notes
        ]
        rows.append(row)

    # Update spreadsheet with data
    if rows:
        worksheet.update(values=rows, range_name=f'A2:J{len(rows)+1}')

    # Set column widths
    worksheet.columns_auto_resize(0, len(headers[0]))

    # Add data validation for Sets column (1-10)
    validation_rule = DataValidationRule(
        BooleanCondition('NUMBER_BETWEEN', ['1', '10']),
        showCustomUi=True
    )
    set_data_validation_for_cell_range(worksheet, f'C2:C{len(rows)+1}', validation_rule)

    # Add formulas for automatic calculations
    last_row = len(rows) + 1
    worksheet.format(f'A2:J{last_row}', {
        'numberFormat': {'type': 'NUMBER'}
    })

    # Share with additional users if provided
    if share_with:
        if isinstance(share_with, str):
            share_with = [share_with]
        
        for email in share_with:
            try:
                spreadsheet.share(
                    email,
                    perm_type='user',
                    role='writer',
                    notify=True
                )
                print(f"Shared spreadsheet with {email}")
            except Exception as e:
                print(f"Failed to share with {email}: {str(e)}")

    print(f"Spreadsheet created: {spreadsheet.url}")
    return spreadsheet.url

if __name__ == "__main__":
    # Example usage
    # Add credentials path argument (optional)
    credentials_path = input("Enter path to service account credentials (or press Enter for default): ").strip() or None
    
    # Get initial pushups with default of 3
    while True:
        try:
            initial_pushups_str = input("What is the max number of pushups you want to do in a single set during the first week? [default: 3]: ").strip()
            if not initial_pushups_str:
                initial_pushups = 3
                break
            initial_pushups = int(initial_pushups_str)
            if initial_pushups > 0:
                break
            print("Please enter a positive number")
        except ValueError:
            print("Please enter a valid number")
    
    # Calculate default dates
    today = datetime.now().date()
    days_until_monday = (7 - today.weekday()) % 7  # 0 if today is Monday
    default_start = today + timedelta(days=days_until_monday)
    default_end = default_start + timedelta(weeks=52, days=4)  # 52 weeks plus 4 days to reach Friday
    
    # Get start date with default
    while True:
        try:
            start_date_str = input(f"Enter start date (YYYY-MM-DD) [default: {default_start}]: ").strip()
            if not start_date_str:
                start_date = datetime.combine(default_start, datetime.min.time())
                break
            start_date = datetime.strptime(start_date_str, '%Y-%m-%d')
            break
        except ValueError:
            print("Invalid date format. Please use YYYY-MM-DD")
    
    # Get end date with default
    while True:
        try:
            end_date_str = input(f"Enter end date (YYYY-MM-DD) [default: {default_end}]: ").strip()
            if not end_date_str:
                end_date = datetime.combine(default_end, datetime.min.time())
                break
            end_date = datetime.strptime(end_date_str, '%Y-%m-%d')
            if end_date >= start_date:
                break
            print("End date must be after start date")
        except ValueError:
            print("Invalid date format. Please use YYYY-MM-DD")
    
    # Get owner email
    owner_email = input("Enter your Google account email (to own the spreadsheet): ").strip()
    
    # Get additional sharing emails
    share_with_str = input("Enter additional email address(es) to share with (comma-separated, or press Enter to skip): ").strip()
    share_with = [email.strip() for email in share_with_str.split(',')] if share_with_str else None
    
    try:
        spreadsheet_url = create_pushup_spreadsheet(
            initial_pushups, 
            start_date, 
            end_date,
            owner_email=owner_email,
            share_with=share_with,
            credentials_path=credentials_path
        )
        print(f"Access your pushup tracker at: {spreadsheet_url}")
    except Exception as e:
        print(f"Error creating spreadsheet: {str(e)}") 